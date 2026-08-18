import os
import sys
import time
import uuid
import logging
from typing import List, Dict, Optional
from pathlib import Path
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add project root directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_pipeline import RAGPipeline
from src.llm_handler import LLMHandler
from src.conversation_manager import ConversationManager
from src.query_expansion import QueryExpander
from src.response_validation import ResponseValidator
from src.metrics import RAGMetrics

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global instances
rag_pipeline: Optional[RAGPipeline] = None
llm_handler: Optional[LLMHandler] = None
conversation_manager: Optional[ConversationManager] = None
query_expander: Optional[QueryExpander] = None
response_validator: Optional[ResponseValidator] = None
metrics = RAGMetrics()

def init_services():
    """Ensure RAG system services are initialized"""
    global rag_pipeline, llm_handler, conversation_manager
    global query_expander, response_validator
    
    if rag_pipeline is not None:
        return

    logger.info("🚀 Initializing RAG System Backend...")
    
    embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chunk_size = int(os.getenv("CHUNK_SIZE", 500))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 100))
    top_k = int(os.getenv("TOP_K_RESULTS", 5))

    rag_pipeline = RAGPipeline(
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k
    )
    
    provider = os.getenv('LLM_PROVIDER', 'openai')
    model = os.getenv('OPENAI_MODEL', 'gpt-4')
    llm_handler = LLMHandler(provider=provider, model=model)
    
    conversation_manager = ConversationManager(rag_pipeline.vector_store)
    query_expander = QueryExpander(llm_handler)
    response_validator = ResponseValidator(llm_handler)
    
    logger.info("✅ RAG System Backend ready!")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    init_services()
    yield
    if rag_pipeline:
        rag_pipeline.close()

# Initialize FastAPI
app = FastAPI(
    title="RAG System API",
    description="Production-Ready Document Q&A with LLMs",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class QueryRequest(BaseModel):
    session_id: str
    doc_id: int
    query: str
    use_query_expansion: bool = False
    top_k: int = 5

class QueryResponse(BaseModel):
    session_id: str
    query: str
    response: str
    sources: List[Dict]
    retrieval_time: float
    generation_time: float
    confidence: float

class DocumentResponse(BaseModel):
    doc_id: int
    filename: str
    chunks_created: int
    status: str

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    init_services()
    return {
        "status": "healthy", 
        "service": "RAG API v1.0",
        "vector_store": "pgvector (or in-memory fallback)",
        "llm_provider": os.getenv("LLM_PROVIDER", "openai")
    }

@app.post("/upload-document", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and ingest a document into vector store"""
    init_services()
    try:
        temp_dir = Path("data/raw")
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = temp_dir / f"{uuid.uuid4()}_{file.filename}"
        
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        logger.info(f"Ingesting uploaded file: {file.filename}")
        result = rag_pipeline.ingest_document(str(file_path))
        
        if result['status'] == 'success':
            return DocumentResponse(
                doc_id=int(result['doc_id']) if str(result['doc_id']).isdigit() else 1,
                filename=file.filename,
                chunks_created=result['chunks_created'],
                status="uploaded"
            )
        else:
            raise HTTPException(status_code=400, detail=result.get('message', 'Upload failed'))
    
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/create-session")
async def create_session(doc_id: int):
    """Create new conversation session for a document ID"""
    init_services()
    try:
        session_id = str(uuid.uuid4())
        conversation_manager.create_session(session_id, doc_id)
        return {"session_id": session_id, "doc_id": doc_id}
    except Exception as e:
        logger.error(f"Session creation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """Query document with full RAG pipeline"""
    init_services()
    try:
        metrics.record_query(success=False)
        
        # 1. Expand query if requested
        queries = [request.query]
        if request.use_query_expansion:
            queries = query_expander.expand_query(request.query)
        
        # 2. Retrieve relevant chunks using vector similarity
        retrieval_start = time.time()
        retrieved_chunks = rag_pipeline.retrieve_context(
            queries[0],
            doc_id=request.doc_id,
            top_k=request.top_k
        )
        retrieval_time = time.time() - retrieval_start
        
        if not retrieved_chunks:
            return QueryResponse(
                session_id=request.session_id,
                query=request.query,
                response="No relevant information found in the document.",
                sources=[],
                retrieval_time=retrieval_time,
                generation_time=0.0,
                confidence=0.0
            )
        
        # 3. Format context string
        context = rag_pipeline.format_context(retrieved_chunks)
        
        # Include conversation history context
        history_context = conversation_manager.get_context_window(request.session_id)
        full_context = f"{history_context}\n\n{context}" if history_context else context

        # 4. Generate LLM response
        generation_start = time.time()
        response = llm_handler.generate_response(
            context=full_context,
            query=request.query,
            temperature=0.7,
            max_tokens=1000
        )
        generation_time = time.time() - generation_start
        
        # 5. Add citations & compute confidence metric
        response = response_validator.add_citations(response, retrieved_chunks)
        confidence = sum(c.get('similarity', 0.0) for c in retrieved_chunks) / len(retrieved_chunks)
        
        # 6. Store conversation turn
        conversation_manager.add_turn(
            request.session_id,
            request.query,
            response,
            retrieved_chunks,
            response_time=retrieval_time + generation_time
        )
        
        # 7. Record metrics
        metrics.record_retrieval(retrieval_time, len(retrieved_chunks), confidence)
        metrics.record_generation(generation_time)
        metrics.record_query(success=True)
        
        return QueryResponse(
            session_id=request.session_id,
            query=request.query,
            response=response,
            sources=[{
                'chunk_id': c['chunk_id'],
                'similarity': c.get('similarity', 0.0),
                'preview': c['text'][:100]
            } for c in retrieved_chunks],
            retrieval_time=retrieval_time,
            generation_time=generation_time,
            confidence=round(confidence, 4)
        )
    
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """Get session details and conversation history"""
    init_services()
    try:
        summary = conversation_manager.get_session_summary(session_id)
        if not summary:
            raise HTTPException(status_code=404, detail="Session not found")
        return summary
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """Get system metrics summary"""
    init_services()
    return metrics.get_summary()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

from typing import List, Dict, Optional
import os
import uuid
import logging
from dotenv import load_dotenv

from src.document_loader import DocumentLoader
from src.chunking import DocumentChunker
from src.embeddings import EmbeddingGenerator
from src.vector_store import PgVectorStore

load_dotenv()
logger = logging.getLogger(__name__)

class RAGPipeline:
    """End-to-end RAG pipeline coordinating document ingestion and retrieval"""
    
    def __init__(self, 
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 chunk_size: int = 500,
                 chunk_overlap: int = 100,
                 top_k: int = 5):
        
        logger.info("Initializing RAG Pipeline...")
        
        self.loader = DocumentLoader()
        self.chunker = DocumentChunker(chunk_size=chunk_size, overlap=chunk_overlap)
        self.embedder = EmbeddingGenerator(embedding_model)
        self.vector_store = PgVectorStore()
        self.top_k = top_k
        
        logger.info("✅ RAG Pipeline initialized")

    def ingest_document(self, file_path: str) -> Dict:
        """Ingest a document through the full pipeline"""
        try:
            logger.info(f"Loading document: {file_path}")
            doc = self.loader.load_document(file_path)
            
            doc_id = self.vector_store.store_document(
                title=doc['filename'],
                file_type=doc['file_type'],
                file_path=file_path,
                content=doc['content'][:1000]
            )
            
            logger.info("Chunking document into smaller pieces...")
            chunks = self.chunker.chunk_document(doc['content'], str(doc_id))
            
            logger.info(f"Generating embeddings for {len(chunks)} chunks...")
            chunks_with_embeddings = self.embedder.encode_chunks(chunks)
            
            logger.info("Storing chunks in vector database...")
            self.vector_store.store_chunks(chunks_with_embeddings)
            
            return {
                'status': 'success',
                'doc_id': doc_id,
                'filename': doc['filename'],
                'chunks_created': len(chunks),
                'message': f"Successfully ingested {doc['filename']}"
            }
        
        except Exception as e:
            logger.error(f"Error ingesting document {file_path}: {e}")
            return {
                'status': 'error',
                'message': str(e)
            }

    def retrieve_context(self, query: str, doc_id: Optional[int] = None, 
                        top_k: Optional[int] = None) -> List[Dict]:
        """Retrieve relevant chunks for a query using vector similarity"""
        try:
            top_k_count = top_k or self.top_k
            
            query_embedding = self.embedder.encode_text(query)
            
            logger.info(f"Retrieving top {top_k_count} relevant chunks...")
            results = self.vector_store.semantic_search(
                query_embedding.tolist(),
                doc_id=doc_id,
                top_k=top_k_count
            )
            
            logger.info(f"Retrieved {len(results)} relevant chunks")
            return results
        
        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return []

    def format_context(self, retrieved_chunks: List[Dict]) -> str:
        """Format retrieved chunks into a context string"""
        if not retrieved_chunks:
            return "No relevant documents found."

        context = "Retrieved Documents:\n" + "=" * 50 + "\n\n"
        for i, chunk in enumerate(retrieved_chunks, 1):
            similarity = chunk.get('similarity', 0.0)
            context += f"[Chunk {i} - Similarity: {similarity:.3f}]\n"
            context += f"Document ID: {chunk['doc_id']}\n"
            context += f"Content:\n{chunk['text']}\n"
            context += "-" * 50 + "\n\n"
        
        return context

    def get_session_id(self) -> str:
        """Generate unique session ID"""
        return str(uuid.uuid4())

    def close(self):
        """Cleanup vector store resources"""
        self.vector_store.close()
        logger.info("RAG Pipeline closed")

if __name__ == "__main__":
    pipeline = RAGPipeline()
    print("RAGPipeline initialized successfully.")
    pipeline.close()

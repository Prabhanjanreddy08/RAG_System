import os
import pytest
from src.document_loader import DocumentLoader
from src.chunking import DocumentChunker
from src.embeddings import EmbeddingGenerator
from src.vector_store import PgVectorStore
from src.rag_pipeline import RAGPipeline
from src.conversation_manager import ConversationManager
from src.llm_handler import LLMHandler

def test_document_loader(tmp_path):
    loader = DocumentLoader()
    test_file = tmp_path / "sample.txt"
    test_file.write_text("Python is a popular programming language for AI and machine learning.")
    
    doc = loader.load_document(str(test_file))
    assert doc['filename'] == "sample.txt"
    assert doc['file_type'] == ".txt"
    assert "Python is a popular" in doc['content']

def test_chunker():
    chunker = DocumentChunker(chunk_size=100, overlap=20)
    text = "First sentence about coding. Second sentence about AI. Third sentence about databases."
    chunks = chunker.chunk_document(text, doc_id="test_1")
    assert len(chunks) > 0
    assert 'text' in chunks[0]
    assert 'metadata' in chunks[0]
    assert chunks[0]['metadata']['doc_id'] == "test_1"

def test_embeddings():
    generator = EmbeddingGenerator()
    texts = ["Machine Learning", "Artificial Intelligence"]
    embeddings = generator.encode_batch(texts)
    assert embeddings.shape[0] == 2
    assert embeddings.shape[1] == generator.get_embedding_dimension()

def test_vector_store():
    store = PgVectorStore()
    doc_id = store.store_document("Test Document", ".txt", "/test.txt", "Sample text content")
    assert doc_id > 0
    
    chunks = [{
        'text': 'Sample text content',
        'embedding': [0.1] * 384,
        'metadata': {'doc_id': doc_id, 'chunk_index': 0, 'char_count': 19}
    }]
    store.store_chunks(chunks)
    
    results = store.semantic_search([0.1] * 384, doc_id=doc_id, top_k=1)
    assert len(results) >= 1
    assert results[0]['doc_id'] == doc_id
    store.close()

def test_rag_pipeline(tmp_path):
    pipeline = RAGPipeline()
    sample_file = tmp_path / "doc.txt"
    sample_file.write_text("FastAPI is a modern web framework for building APIs with Python.")
    
    ingest_res = pipeline.ingest_document(str(sample_file))
    assert ingest_res['status'] == 'success'
    
    retrieved = pipeline.retrieve_context("What is FastAPI?", doc_id=ingest_res['doc_id'])
    assert isinstance(retrieved, list)
    
    formatted = pipeline.format_context(retrieved)
    assert "Retrieved Documents" in formatted or "No relevant" in formatted
    pipeline.close()

def test_conversation_manager():
    manager = ConversationManager()
    session = manager.create_session("session_123", doc_id=1)
    assert session['doc_id'] == 1
    
    turn = manager.add_turn("session_123", "Query?", "Answer.", chunks=[])
    assert turn['turn_number'] == 1
    assert len(manager.conversations["session_123"]['turns']) == 1

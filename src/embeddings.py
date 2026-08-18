from typing import List, Dict
import numpy as np
import logging

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Generate embeddings using Sentence Transformers"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize embedding model
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model_name = model_name
        self.model = None
        self.embedding_dim = 384  # Default MiniLM dimension
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            if hasattr(self.model, "get_embedding_dimension"):
                self.embedding_dim = self.model.get_embedding_dimension()
            elif hasattr(self.model, "get_sentence_embedding_dimension"):
                self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Embedding dimension: {self.embedding_dim}")
        except Exception as e:
            logger.warning(f"Failed to load SentenceTransformer ({e}). Fallback to deterministic pseudo-embeddings.")
            self.model = None

    def encode_text(self, text: str) -> np.ndarray:
        """Encode single text to embedding vector"""
        if self.model is not None:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        else:
            # Deterministic fallback embedding for testing / fallback mode
            np.random.seed(abs(hash(text)) % (2**32))
            vec = np.random.randn(self.embedding_dim).astype(np.float32)
            norm = np.linalg.norm(vec)
            return vec / (norm if norm > 0 else 1.0)
    
    def encode_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode multiple texts efficiently"""
        logger.info(f"Encoding {len(texts)} texts...")
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
            
        if self.model is not None:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            return embeddings
        else:
            embeddings = [self.encode_text(t) for t in texts]
            return np.array(embeddings, dtype=np.float32)
    
    def encode_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """Encode document chunks"""
        if not chunks:
            return []
            
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.encode_batch(texts)
        
        result = []
        for i, chunk in enumerate(chunks):
            chunk_copy = dict(chunk)
            chunk_copy['embedding'] = embeddings[i].tolist()
            result.append(chunk_copy)
        
        return result
    
    def get_embedding_dimension(self) -> int:
        """Get embedding dimension"""
        return self.embedding_dim

if __name__ == "__main__":
    generator = EmbeddingGenerator()
    texts = ["Python programming", "Artificial Intelligence", "Vector database"]
    embeddings = generator.encode_batch(texts)
    print(f"Embeddings shape: {embeddings.shape}")

import statistics
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

class RAGMetrics:
    """Track RAG system performance and operational metrics"""
    
    def __init__(self):
        self.retrieval_times: List[float] = []
        self.generation_times: List[float] = []
        self.chunk_similarities: List[float] = []
        self.total_queries: int = 0
        self.successful_queries: int = 0
    
    def record_retrieval(self, duration: float, num_chunks: int, avg_similarity: float):
        """Record retrieval phase metrics"""
        self.retrieval_times.append(duration)
        self.chunk_similarities.append(avg_similarity)
        logger.info(f"Retrieval: {duration:.3f}s for {num_chunks} chunks (avg sim: {avg_similarity:.3f})")
    
    def record_generation(self, duration: float):
        """Record LLM generation phase metrics"""
        self.generation_times.append(duration)
        logger.info(f"Generation: {duration:.3f}s")
    
    def record_query(self, success: bool):
        """Record query outcome"""
        self.total_queries += 1
        if success:
            self.successful_queries += 1
    
    def get_summary(self) -> Dict:
        """Get summary of system metrics"""
        avg_retrieval = statistics.mean(self.retrieval_times) if self.retrieval_times else 0.0
        avg_generation = statistics.mean(self.generation_times) if self.generation_times else 0.0
        avg_similarity = statistics.mean(self.chunk_similarities) if self.chunk_similarities else 0.0
        success_rate = (self.successful_queries / self.total_queries) if self.total_queries > 0 else 0.0
        total_time = sum(self.retrieval_times) + sum(self.generation_times)

        return {
            'total_queries': self.total_queries,
            'successful_queries': self.successful_queries,
            'success_rate': round(success_rate, 4),
            'avg_retrieval_time': round(avg_retrieval, 4),
            'avg_generation_time': round(avg_generation, 4),
            'avg_chunk_similarity': round(avg_similarity, 4),
            'total_time': round(total_time, 4)
        }

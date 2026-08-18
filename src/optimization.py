import time
import logging
from functools import lru_cache
from typing import List, Generator

logger = logging.getLogger(__name__)

class RAGOptimizer:
    """Utilities for RAG performance optimization, caching, and profiling"""
    
    @staticmethod
    @lru_cache(maxsize=1000)
    def cache_embeddings(text: str) -> tuple:
        """Cache embedding tuples for repeated query texts"""
        # lru_cache requires hashable return type, so tuple is returned
        return ()

    @staticmethod
    def profile_query(func):
        """Decorator to profile execution time of RAG functions"""
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            logger.info(f"[PROFILE] {func.__name__} completed in {duration:.4f}s")
            return result
        return wrapper

    @staticmethod
    def batch_embeddings(texts: List[str], batch_size: int = 32) -> Generator[List[str], None, None]:
        """Yield text batches for memory-efficient encoding"""
        for i in range(0, len(texts), batch_size):
            yield texts[i:i + batch_size]

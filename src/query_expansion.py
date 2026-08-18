from typing import List
import logging

logger = logging.getLogger(__name__)

class QueryExpander:
    """Expand queries using LLM to improve retrieval recall"""
    
    def __init__(self, llm_handler):
        self.llm = llm_handler
    
    def expand_query(self, query: str, num_expansions: int = 3) -> List[str]:
        """Generate query variations for better vector retrieval"""
        if not query or not query.strip():
            return [query]

        prompt = (
            f"Given the following user query, generate {num_expansions} alternate search query variations "
            f"that capture different phrasing or synonyms to find relevant documents. "
            f"Return only the generated queries, one per line without numbering.\n\n"
            f"Query: {query}\n\nVariations:"
        )
        
        try:
            response = self.llm.generate_response(
                context="",
                query=prompt,
                max_tokens=200
            )
            
            lines = response.split('\n')
            variations = []
            for line in lines:
                cleaned = line.strip().lstrip('123456789.-* ')
                if cleaned and cleaned.lower() != query.lower():
                    variations.append(cleaned)
            
            expanded_queries = [query] + variations[:num_expansions]
            logger.info(f"Expanded query into {len(expanded_queries)} variations")
            return expanded_queries
            
        except Exception as e:
            logger.error(f"Error during query expansion: {e}")
            return [query]

if __name__ == "__main__":
    from src.llm_handler import LLMHandler
    handler = LLMHandler()
    expander = QueryExpander(handler)
    res = expander.expand_query("What is the refund policy?")
    print(f"Expanded queries: {res}")

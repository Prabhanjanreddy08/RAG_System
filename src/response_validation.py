from typing import List, Dict
import json
import logging

logger = logging.getLogger(__name__)

class ResponseValidator:
    """Validate responses for grounding and add source citations"""
    
    def __init__(self, llm_handler=None):
        self.llm = llm_handler
    
    def validate_grounding(self, response: str, context: str) -> Dict:
        """Check if response is grounded in provided context"""
        if not context or "No relevant" in context:
            return {
                'is_grounded': False,
                'explanation': "No context available to ground the response."
            }

        if self.llm and self.llm.client:
            validation_prompt = (
                f"Is the following response strictly grounded in the provided context?\n\n"
                f"Context:\n{context}\n\n"
                f"Response:\n{response}\n\n"
                f"Answer with 'YES' or 'NO' on the first line and explain why on the second line."
            )
            
            try:
                res = self.llm.generate_response(
                    context="",
                    query=validation_prompt,
                    max_tokens=150
                )
                is_grounded = 'YES' in res.split('\n')[0].upper()
                return {
                    'is_grounded': is_grounded,
                    'explanation': res
                }
            except Exception as e:
                logger.error(f"Error checking grounding via LLM: {e}")

        # Basic keyword overlap heuristic
        context_words = set(context.lower().split())
        response_words = [w for w in response.lower().split() if len(w) > 3]
        if not response_words:
            return {'is_grounded': True, 'explanation': "Response is too short to check."}

        overlap = sum(1 for w in response_words if w in context_words) / len(response_words)
        is_grounded = overlap > 0.3
        return {
            'is_grounded': is_grounded,
            'explanation': f"Keyword overlap ratio: {overlap:.2f}"
        }
    
    def add_citations(self, response: str, chunks: List[Dict]) -> str:
        """Add source citations [Chunk N] to response if not present"""
        if not chunks or "[Chunk" in response or "Source" in response:
            return response

        cited_response = response.strip()
        cited_response += "\n\n**Sources & References:**\n"
        for i, chunk in enumerate(chunks, 1):
            chunk_id = chunk.get('chunk_id', i)
            similarity = chunk.get('similarity', 0.0)
            preview = chunk.get('text', '')[:80].replace('\n', ' ')
            cited_response += f"- [Chunk {chunk_id}] (Similarity: {similarity:.3f}): \"{preview}...\"\n"

        return cited_response

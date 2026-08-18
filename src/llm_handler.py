from typing import List, Dict, Optional
import os
import logging
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

class LLMHandler:
    """Abstract LLM handler for OpenAI and Anthropic providers"""
    
    def __init__(self, provider: str = "openai", model: Optional[str] = None):
        self.provider = provider.lower()
        self.model = model or os.getenv(f"{self.provider.upper()}_MODEL", "gpt-4")
        self.client = None
        
        if self.provider == "openai":
            self._init_openai()
        elif self.provider == "anthropic":
            self._init_anthropic()
        else:
            logger.warning(f"Unknown provider '{provider}'. Operating in fallback mode.")

    def _init_openai(self):
        """Initialize OpenAI client"""
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key or api_key.startswith("your_"):
            logger.warning("OpenAI API key missing or default. Operating in fallback LLM mode.")
            self.client = None
            return

        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
            logger.info(f"OpenAI initialized with model: {self.model}")
        except Exception as e:
            logger.warning(f"Failed to initialize OpenAI client ({e}). Operating in fallback LLM mode.")
            self.client = None

    def _init_anthropic(self):
        """Initialize Anthropic client"""
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key or api_key.startswith("your_"):
            logger.warning("Anthropic API key missing or default. Operating in fallback LLM mode.")
            self.client = None
            return

        try:
            from anthropic import Anthropic
            self.client = Anthropic(api_key=api_key)
            logger.info(f"Anthropic initialized with model: {self.model}")
        except Exception as e:
            logger.warning(f"Failed to initialize Anthropic client ({e}). Operating in fallback LLM mode.")
            self.client = None

    def generate_response(self, context: str, query: str, 
                         system_prompt: Optional[str] = None,
                         temperature: float = 0.7,
                         max_tokens: int = 1000) -> str:
        """Generate LLM response with context"""
        if not system_prompt:
            system_prompt = self._get_default_prompt()

        if self.client is None:
            return self._generate_fallback(context, query)

        try:
            if self.provider == "openai":
                return self._generate_openai(context, query, system_prompt, temperature, max_tokens)
            elif self.provider == "anthropic":
                return self._generate_anthropic(context, query, system_prompt, temperature, max_tokens)
            else:
                return self._generate_fallback(context, query)
        except Exception as e:
            logger.error(f"Error generating response via {self.provider}: {e}")
            return self._generate_fallback(context, query)

    def _generate_openai(self, context: str, query: str, 
                        system_prompt: str, temperature: float,
                        max_tokens: int) -> str:
        """Generate response using OpenAI"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ]
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content

    def _generate_anthropic(self, context: str, query: str,
                           system_prompt: str, temperature: float,
                           max_tokens: int) -> str:
        """Generate response using Anthropic Claude"""
        message = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_prompt,
            messages=[
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
            ]
        )
        return message.content[0].text

    def _generate_fallback(self, context: str, query: str) -> str:
        """Generate grounded mock response when LLM API keys are unavailable"""
        logger.info("Generating fallback response grounded in context...")
        if not context or "No relevant" in context or len(context.strip()) < 10:
            return "I don't have information about that in the provided documents."

        # Extract top snippet from context
        lines = [line.strip() for line in context.split('\n') if line.strip() and not line.startswith("---") and not line.startswith("=")]
        extracted = lines[:3] if len(lines) >= 3 else lines
        summary = " ".join(extracted)

        return (
            f"Based on the provided context regarding '{query}':\n\n"
            f"{summary}\n\n"
            "(Note: This response was generated using context extraction. Configure OPENAI_API_KEY in .env for full LLM generation.)"
        )

    @staticmethod
    def _get_default_prompt() -> str:
        """Get default system prompt for RAG"""
        return """You are a helpful AI assistant answering questions based on provided documents.

Guidelines:
1. Base your answer ONLY on the provided context
2. If the answer is not in the context, say "I don't have information about that"
3. Cite the source when referencing information
4. Be concise and clear
5. If multiple documents are referenced, indicate which one

Answer in the same language as the question."""

if __name__ == "__main__":
    llm = LLMHandler(provider="openai")
    res = llm.generate_response("The Earth orbits the Sun every 365.25 days.", "How long is a year on Earth?")
    print(f"Sample response:\n{res}")

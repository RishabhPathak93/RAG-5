
# ============================================================================
# FILE: response_generator.py
# ============================================================================
"""Response generation using LLM."""

import ollama
from typing import List, Tuple, Iterator
from config import GENERATION_MODEL, SYSTEM_PROMPT, TEMPERATURE


class ResponseGenerator:
    """Generates responses using retrieved context."""
    
    def __init__(self, model: str = GENERATION_MODEL):
        self.model = model
        self.system_prompt = SYSTEM_PROMPT
    
    def generate(self, query: str, retrieved_chunks: List[Tuple[str, float]], stream: bool = True) -> Iterator[str]:
        """
        Generate response based on query and retrieved context.
        
        Args:
            query: User's question
            retrieved_chunks: List of (chunk, score) tuples from retriever
            stream: Whether to stream the response
            
        Yields:
            Response chunks if streaming, else returns full response
        """
        # Build context from retrieved chunks
        if not retrieved_chunks:
            context = "No relevant information found."
        else:
            context = "\n".join([f"- {chunk}" for chunk, _ in retrieved_chunks])
        
        # Create prompt
        prompt = self._build_prompt(query, context)
        
        # Generate response
        response_stream = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            stream=stream,
            options={
                "temperature": TEMPERATURE,
            }
        )
        
        if stream:
            for chunk in response_stream:
                yield chunk["message"]["content"]
        else:
            return response_stream["message"]["content"]
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build the prompt for the LLM."""
        return f"""Use only the following context to answer the user's question.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {query}
Answer:"""
    
    def generate_with_sources(self, query: str, retrieved_chunks: List[Tuple[str, float]], stream: bool = True):
        """
        Generate response and include source information.
        
        Args:
            query: User's question
            retrieved_chunks: List of (chunk, score) tuples
            stream: Whether to stream the response
        """
        # First show sources
        print("\n📖 Sources:")
        for i, (chunk, score) in enumerate(retrieved_chunks, 1):
            print(f"  [{i}] (score: {score:.3f}) {chunk[:100]}...")
        
        print("\n🤖 Response:\n")
        
        # Then generate response
        for chunk in self.generate(query, retrieved_chunks, stream):
            print(chunk, end="", flush=True)
        
        print("\n")


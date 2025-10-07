# ============================================================================
# FILE: embeddings.py
# ============================================================================
"""Embedding generation and similarity computation."""

import ollama
import numpy as np
from functools import lru_cache
from config import EMBEDDING_MODEL


class EmbeddingService:
    """Handles embedding generation with caching."""
    
    def __init__(self, model=EMBEDDING_MODEL):
        self.model = model
        self._cache = {}
    
    @lru_cache(maxsize=1000)
    def get_embedding(self, text):
        """Generate embeddings with caching for faster retrieval."""
        if text in self._cache:
            return self._cache[text]
        
        response = ollama.embed(model=self.model, input=text)
        embedding = np.array(response["embeddings"][0], dtype=np.float32)
        self._cache[text] = embedding
        return embedding
    
    def batch_embed(self, texts):
        """Generate embeddings for multiple texts at once (faster)."""
        # Ollama supports batch embedding
        response = ollama.embed(model=self.model, input=texts)
        embeddings = [np.array(emb, dtype=np.float32) for emb in response["embeddings"]]
        
        # Cache results
        for text, emb in zip(texts, embeddings):
            self._cache[text] = emb
        
        return embeddings
    
    @staticmethod
    def cosine_similarity(a, b):
        """Optimized cosine similarity computation."""
        # Normalize once for efficiency
        a_norm = a / np.linalg.norm(a)
        b_norm = b / np.linalg.norm(b)
        return np.dot(a_norm, b_norm)
    
    @staticmethod
    def batch_cosine_similarity(query_vec, embeddings):
        """Compute similarities for all embeddings at once (vectorized)."""
        query_norm = query_vec / np.linalg.norm(query_vec)
        embeddings_array = np.array(embeddings)
        norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
        embeddings_norm = embeddings_array / norms
        similarities = np.dot(embeddings_norm, query_norm)
        return similarities


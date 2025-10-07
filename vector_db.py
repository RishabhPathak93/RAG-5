
# ============================================================================
# FILE: vector_db.py
# ============================================================================
"""Vector database for storing and retrieving embeddings."""

import pickle
import numpy as np
from typing import List, Tuple
from config import VECTOR_DB_PATH


class VectorDatabase:
    """Efficient vector database with persistence."""
    
    def __init__(self):
        self.chunks = []
        self.embeddings = []
    
    def add(self, chunk: str, embedding: np.ndarray):
        """Add a single chunk and its embedding."""
        self.chunks.append(chunk)
        self.embeddings.append(embedding)
    
    def batch_add(self, chunks: List[str], embeddings: List[np.ndarray]):
        """Add multiple chunks at once (faster)."""
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)
    
    def search(self, query_embedding: np.ndarray, top_n: int = 3) -> List[Tuple[str, float]]:
        """Fast vectorized similarity search."""
        if not self.embeddings:
            return []
        
        # Vectorized computation
        embeddings_array = np.array(self.embeddings)
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        
        # Normalize all embeddings at once
        norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
        embeddings_norm = embeddings_array / norms
        
        # Compute all similarities at once
        similarities = np.dot(embeddings_norm, query_norm)
        
        # Get top N indices
        top_indices = np.argsort(similarities)[-top_n:][::-1]
        
        results = [(self.chunks[i], float(similarities[i])) for i in top_indices]
        return results
    
    def save(self, path: str = VECTOR_DB_PATH):
        """Persist database to disk."""
        with open(path, 'wb') as f:
            pickle.dump({'chunks': self.chunks, 'embeddings': self.embeddings}, f)
        print(f"💾 Database saved to {path}")
    
    def load(self, path: str = VECTOR_DB_PATH):
        """Load database from disk."""
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
                self.chunks = data['chunks']
                self.embeddings = data['embeddings']
            print(f"✅ Loaded {len(self.chunks)} chunks from {path}")
            return True
        except FileNotFoundError:
            print(f"⚠️ No saved database found at {path}")
            return False
    
    def clear(self):
        """Clear all data."""
        self.chunks = []
        self.embeddings = []
    
    def __len__(self):
        return len(self.chunks)


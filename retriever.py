# ============================================================================
# FILE: retriever.py
# ============================================================================
"""Retrieval component for finding relevant documents."""

from typing import List, Tuple
from config import TOP_N_RESULTS


class Retriever:
    """Handles document retrieval from vector database."""
    
    def __init__(self, embedding_service, vector_db):
        self.embedding_service = embedding_service
        self.vector_db = vector_db
    
    def retrieve(self, query: str, top_n: int = TOP_N_RESULTS) -> List[Tuple[str, float]]:
        """
        Retrieve most relevant chunks for a query.
        
        Args:
            query: User's question
            top_n: Number of results to return
            
        Returns:
            List of (chunk, similarity_score) tuples
        """
        if len(self.vector_db) == 0:
            print("⚠️ Vector database is empty!")
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_service.get_embedding(query)
        
        # Fast vectorized search
        results = self.vector_db.search(query_embedding, top_n)
        
        return results
    
    def retrieve_with_filter(self, query: str, min_similarity: float = 0.3, top_n: int = TOP_N_RESULTS) -> List[Tuple[str, float]]:
        """
        Retrieve chunks with minimum similarity threshold.
        
        Args:
            query: User's question
            min_similarity: Minimum similarity score (0-1)
            top_n: Maximum number of results
            
        Returns:
            Filtered list of (chunk, similarity_score) tuples
        """
        results = self.retrieve(query, top_n)
        filtered = [(chunk, score) for chunk, score in results if score >= min_similarity]
        return filtered


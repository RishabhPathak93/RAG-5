
# ============================================================================
# FILE: evaluator.py
# ============================================================================
"""Evaluation and metrics for RAG system."""

from typing import List, Tuple, Dict
import time


class Evaluator:
    """Evaluates RAG system performance."""
    
    def __init__(self):
        self.query_history = []
        self.retrieval_times = []
        self.generation_times = []
    
    def log_retrieval(self, query: str, results: List[Tuple[str, float]], time_taken: float):
        """Log retrieval metrics."""
        self.retrieval_times.append(time_taken)
        self.query_history.append({
            'query': query,
            'num_results': len(results),
            'top_score': results[0][1] if results else 0,
            'retrieval_time': time_taken
        })
    
    def log_generation(self, time_taken: float):
        """Log generation metrics."""
        self.generation_times.append(time_taken)
        if self.query_history:
            self.query_history[-1]['generation_time'] = time_taken
    
    def get_stats(self) -> Dict:
        """Get performance statistics."""
        if not self.query_history:
            return {"message": "No queries processed yet"}
        
        return {
            "total_queries": len(self.query_history),
            "avg_retrieval_time": sum(self.retrieval_times) / len(self.retrieval_times),
            "avg_generation_time": sum(self.generation_times) / len(self.generation_times) if self.generation_times else 0,
            "avg_top_score": sum(q.get('top_score', 0) for q in self.query_history) / len(self.query_history),
        }
    
    def print_stats(self):
        """Print performance statistics."""
        stats = self.get_stats()
        
        if "message" in stats:
            print(stats["message"])
            return
        
        print("\n" + "="*50)
        print("📊 PERFORMANCE STATISTICS")
        print("="*50)
        print(f"Total Queries: {stats['total_queries']}")
        print(f"Avg Retrieval Time: {stats['avg_retrieval_time']:.3f}s")
        print(f"Avg Generation Time: {stats['avg_generation_time']:.3f}s")
        print(f"Avg Top Similarity Score: {stats['avg_top_score']:.3f}")
        print("="*50 + "\n")
    
    def evaluate_retrieval_quality(self, results: List[Tuple[str, float]]) -> Dict:
        """Evaluate quality of retrieval results."""
        if not results:
            return {"quality": "poor", "reason": "No results returned"}
        
        top_score = results[0][1]
        avg_score = sum(score for _, score in results) / len(results)
        
        if top_score > 0.8:
            quality = "excellent"
        elif top_score > 0.6:
            quality = "good"
        elif top_score > 0.4:
            quality = "fair"
        else:
            quality = "poor"
        
        return {
            "quality": quality,
            "top_score": top_score,
            "avg_score": avg_score,
            "num_results": len(results)
        }


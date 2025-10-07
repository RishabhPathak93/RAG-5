
# ============================================================================
# FILE: datastore.py
# ============================================================================
"""Central datastore orchestrating all components."""

import time
from config import VECTOR_DB_PATH
from embeddings import EmbeddingService
from vector_db import VectorDatabase
from indexer import Indexer
from retriever import Retriever
from response_generator import ResponseGenerator
from evaluator import Evaluator


class Datastore:
    """Central orchestrator for the RAG system."""
    
    def __init__(self, load_existing: bool = True):
        """
        Initialize the datastore with all components.
        
        Args:
            load_existing: Whether to load existing vector database
        """
        print("🚀 Initializing RAG System...")
        
        # Initialize components
        self.embedding_service = EmbeddingService()
        self.vector_db = VectorDatabase()
        self.indexer = Indexer(self.embedding_service, self.vector_db)
        self.retriever = Retriever(self.embedding_service, self.vector_db)
        self.generator = ResponseGenerator()
        self.evaluator = Evaluator()
        
        # Try to load existing database
        if load_existing:
            self.vector_db.load(VECTOR_DB_PATH)
        
        print("✅ RAG System initialized!\n")
    
    def index_dataset(self, file_path: str, batch_size: int = 32):
        """
        Index a dataset file.
        
        Args:
            file_path: Path to the dataset
            batch_size: Batch size for processing (larger = faster)
        """
        success = self.indexer.load_and_index(file_path, batch_size)
        if success:
            self.save_database()
        return success
    
    def query(self, question: str, top_n: int = 3, show_sources: bool = True):
        """
        Process a user query.
        
        Args:
            question: User's question
            top_n: Number of chunks to retrieve
            show_sources: Whether to display source information
        """
        # Retrieval
        start_time = time.time()
        retrieved = self.retriever.retrieve(question, top_n)
        retrieval_time = time.time() - start_time
        
        # Log retrieval metrics
        self.evaluator.log_retrieval(question, retrieved, retrieval_time)
        
        if not retrieved:
            print("⚠️ No relevant information found in the database.")
            return
        
        # Evaluate retrieval quality
        quality = self.evaluator.evaluate_retrieval_quality(retrieved)
        
        # Generate response
        start_time = time.time()
        if show_sources:
            self.generator.generate_with_sources(question, retrieved, stream=True)
        else:
            print("\n🤖 Response:\n")
            for chunk in self.generator.generate(question, retrieved, stream=True):
                print(chunk, end="", flush=True)
            print("\n")
        
        generation_time = time.time() - start_time
        self.evaluator.log_generation(generation_time)
        
        # Show quality indicator
        print(f"📈 Retrieval Quality: {quality['quality'].upper()} (score: {quality['top_score']:.3f})")
    
    def save_database(self, path: str = VECTOR_DB_PATH):
        """Save vector database to disk."""
        self.vector_db.save(path)
    
    def get_stats(self):
        """Get system statistics."""
        return {
            "database_size": len(self.vector_db),
            "performance": self.evaluator.get_stats()
        }
    
    def print_stats(self):
        """Print system statistics."""
        stats = self.get_stats()
        print(f"\n📊 Database contains {stats['database_size']} chunks")
        self.evaluator.print_stats()
    
    def clear_database(self):
        """Clear the vector database."""
        self.vector_db.clear()
        print("🗑️ Database cleared!")



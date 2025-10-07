
# ============================================================================
# FILE: indexer.py
# ============================================================================
"""Data indexing and preprocessing."""

import os
from typing import List


class Indexer:
    """Handles document indexing with optimized batch processing."""
    
    def __init__(self, embedding_service, vector_db):
        self.embedding_service = embedding_service
        self.vector_db = vector_db
    
    def load_and_index(self, file_path: str, batch_size: int = 32):
        """
        Load dataset and index with batch processing for speed.
        
        Args:
            file_path: Path to the dataset file
            batch_size: Number of chunks to process at once (larger = faster)
        """
        if not os.path.exists(file_path):
            print(f"❌ Dataset file not found: {file_path}")
            return False
        
        # Read all lines
        with open(file_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        
        print(f"📚 Loaded {len(lines)} chunks from {file_path}")
        
        # Batch processing for speed
        total_batches = (len(lines) + batch_size - 1) // batch_size
        
        for i in range(0, len(lines), batch_size):
            batch = lines[i:i + batch_size]
            batch_num = i // batch_size + 1
            
            print(f"🔹 Processing batch {batch_num}/{total_batches}...", end="\r")
            
            # Generate embeddings for the entire batch at once
            embeddings = self.embedding_service.batch_embed(batch)
            
            # Add to database
            self.vector_db.batch_add(batch, embeddings)
        
        print(f"\n✅ Indexing complete! {len(self.vector_db)} chunks indexed.")
        return True
    
    def index_text(self, text: str):
        """Index a single text chunk."""
        embedding = self.embedding_service.get_embedding(text)
        self.vector_db.add(text, embedding)
    
    def index_texts(self, texts: List[str], batch_size: int = 32):
        """Index multiple texts with batch processing."""
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.embedding_service.batch_embed(batch)
            self.vector_db.batch_add(batch, embeddings)
        
        print(f"✅ Indexed {len(texts)} new chunks.")



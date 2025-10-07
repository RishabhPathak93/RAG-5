# ============================================================================
# FILE: config.py
# ============================================================================
"""Configuration settings for the RAG system."""

# Model configurations
EMBEDDING_MODEL = "deepseek-coder:1.3b"
GENERATION_MODEL = "codellama:7b"

# Retrieval settings
TOP_N_RESULTS = 3

# Database settings
VECTOR_DB_PATH = "vector_db.pkl"
CACHE_EMBEDDINGS = True

# Generation settings
SYSTEM_PROMPT = "You are a helpful RAG assistant."
TEMPERATURE = 0.7



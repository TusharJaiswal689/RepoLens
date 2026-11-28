from pathlib import Path

# vector db
CHROMA_PATH = Path("app/chromadb")
COLLECTION_NAME = "testrag_iteration_2"

# storage and data paths
FILE_PATH = Path("app/data/OOPs_revision.pdf")

# persistence file paths
HASH_FILE = Path("app/storage/document_hashes.json")
DOCSTORE_PATH = Path("app/storage/docstore.json")
CACHE_PATH = Path("app/storage/ingestion_cache.json")

# models
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "qwen2.5:3b"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REWRITER_MODEL = "qwen2.5:3b"

# file_validation.py
MAX_FILE_SIZE = 50 * 1024 * 1024
SUPPORTED_EXTS = {".pdf", ".txt", ".md"}


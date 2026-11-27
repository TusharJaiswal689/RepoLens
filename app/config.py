from pathlib import Path

COLLECTION_NAME = "testrag_iteration_1"

FILE_PATH = Path("app/data/90DayGym.pdf")
CHROMA_PATH = Path("app/chromadb")

HASH_FILE = Path("app/storage/document_hashes.json")
DOCSTORE_PATH = Path("app/storage/docstore.json")
CACHE_PATH = Path("app/storage/ingestion_cache.json")

EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "qwen2.5:3b"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REWRITER_MODEL = "qwen2.5:3b"


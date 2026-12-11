from pathlib import Path
import os
from sqlalchemy.engine import URL
from dotenv import load_dotenv

load_dotenv()

# PostgreSQL configuration
DB_HOST = "localhost"
DB_PORT = 5432
DB_NAME = "repolens_db"
DB_USER = "postgres"
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_URL = URL.create(
    drivername="postgresql+asyncpg",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME,
)

# PostgreSQL storage
DB_SCHEMA = "public"
VECTOR_TABLE = "embeddings"
DOCSTORE_TABLE = "docstore"
EMBED_DIM = 768

# models
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "qwen2.5:3b"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REWRITER_MODEL = "qwen2.5:3b"

# file_validation.py
MAX_FILE_SIZE = 50 * 1024 * 1024

# server secret
SECRET = os.getenv("SECRET")
ALGORITHM= os.getenv("ALGORITHM")
ACCESS_TOKEN_EXPIRY= int(os.getenv("ACCESS_TOKEN_EXPIRY"))

# vector db
# CHROMA_PATH = Path("app/chromadb")
# COLLECTION_NAME = "testrag_iteration_1"

# storage and data paths
# FILE_PATH = Path("data/90DayGym.pdf")
# FILE_PATH = Path("data/control.txt")
# FILE_PATH = Path("data/lifecycle_test.pdf")

# persistence file paths
# HASH_FILE = Path("app/storage/document_hashes.json")
# DOCSTORE_PATH = Path("app/storage/docstore.json")
# CACHE_PATH = Path("app/storage/ingestion_cache.json")


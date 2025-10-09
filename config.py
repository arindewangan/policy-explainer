import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment
load_dotenv(Path(__file__).parent / ".env")
load_dotenv()

logging.basicConfig(level=logging.INFO)

class Config:
    CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "chroma_db")
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "policy_documents")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    MAX_FILE_SIZE_MB = 10
    DEFAULT_K = 5
    SIMILARITY_THRESHOLD = 0.8
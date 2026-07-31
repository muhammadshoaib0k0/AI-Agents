import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Copy .env.example to .env and fill in your key "
        "(get one at https://aistudio.google.com/apikey)."
    )

EMBEDDING_MODEL = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
GENERATION_MODEL = os.environ.get("GEMINI_GENERATION_MODEL", "gemini-flash-latest")
EMBEDDING_DIMENSIONS = 3072

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 3

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "data" / "docs"
IMAGES_DIR = ROOT_DIR / "data" / "images"
STORE_PATH = ROOT_DIR / "data" / "vector_store.json"

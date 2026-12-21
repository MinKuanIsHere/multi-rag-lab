import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
DB_PATH = DATA_DIR / "rag.db"
CASES_DIR = DATA_DIR / "cases"

GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://litellm:4000")
GATEWAY_KEY = os.environ.get("LITELLM_MASTER_KEY", "")

CONTEXT_K = 3
RETRIEVE_N = 5
RRF_K = 60
CHUNK_CHARS = 800
CHUNK_OVERLAP = 100
MAX_PAGES = 60
MAX_QUERY_PIXELS = 25_000_000
RENDER_DPI = 200

"""Paths and constants in ONE place. Paths do not depend on the current directory."""
import os
from pathlib import Path

try:  # optional: only needed if you use a .env file
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"                  # raw XML downloaded from legislation.gov.uk
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
CACHE_DIR = ROOT / ".cache"         # fastembed model files

DB = DATA / "law.db"
VEC = DATA / "vectors.npy"
VEC_META = DATA / "vectors_meta.json"
EMBED_CACHE = DATA / "embed_cache.pkl"

EMB_MODEL = "BAAI/bge-small-en-v1.5"        # English only, ~130 MB, 384 dims
MODEL = os.getenv("DA_MODEL", "claude-sonnet-5-5")

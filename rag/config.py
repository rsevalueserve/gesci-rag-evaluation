"""Shared RAG configuration. Every value can be overridden with an environment variable
of the same name, so experiments run without editing code, e.g.:

    TOP_K=8 python -m rag.ask_question "..."
    CHUNK_WORDS=500 OVERLAP_WORDS=100 NAMESPACE=hr-500-100 python -m rag.index_pdf
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


TXT_PATH = os.getenv("TXT_PATH", str(DATA_DIR / "Gesci_Project.txt"))
INDEX_NAME = os.getenv("INDEX_NAME", "gesci-rag")
NAMESPACE = os.getenv("NAMESPACE", "gesci-hr-manual")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = _int("EMBED_DIM", 768)          # must match the Pinecone index dimension
CHUNK_WORDS = _int("CHUNK_WORDS", 1000)     # words per chunk
OVERLAP_WORDS = _int("OVERLAP_WORDS", 200)  # words shared between consecutive chunks
EMBED_BATCH = _int("EMBED_BATCH", 50)       # chunks per embedding call (operational only)
UPSERT_BATCH = _int("UPSERT_BATCH", 20)     # vectors per Pinecone upsert (operational only)
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "words")  # "words" or "sections"
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
TOP_K = _int("TOP_K", 5)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.8-flash")


def as_dict() -> dict:
    """Configuration snapshot to record alongside evaluation results."""
    return {
        "index_name": INDEX_NAME,
        "namespace": NAMESPACE,
        "embed_model": EMBED_MODEL,
        "embed_dim": EMBED_DIM,
        "chunk_strategy": CHUNK_STRATEGY,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "llm_model": LLM_MODEL,
        "top_k": TOP_K,
        "judge_model": JUDGE_MODEL,
    }

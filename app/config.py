"""Application settings, read once from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

# dense: embeddings seuls | hybrid: embeddings + BM25 (RRF) | hybrid_rerank: hybrid + cross-encoder
RETRIEVAL_MODES = ("dense", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = None
    llm_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 3
    max_upload_mb: int = 20
    max_documents: int = 20
    # If set, every endpoint except /health requires the header "X-API-Key: <value>".
    api_key: str | None = None
    allowed_origins: tuple[str, ...] = ()
    # Where uploaded PDFs are written temporarily (None = system temp directory).
    tmp_dir: str | None = None
    # --- retrieval strategy ---
    retrieval_mode: str = "hybrid_rerank"
    # How many candidates each search returns before fusion / reranking.
    candidate_k: int = 20
    # RRF constant: 60 is the value from the original paper.
    rrf_k: int = 60
    # Multilingual cross-encoder (FR/EN). Heavier alternative:
    # BAAI/bge-reranker-v2-m3 (2.2 GB, same hit rate here but ~13x slower)
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_settings() -> Settings:
    origins = tuple(o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip())
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        llm_model=os.getenv("LLM_MODEL", Settings.llm_model),
        embedding_model=os.getenv("EMBEDDING_MODEL", Settings.embedding_model),
        chunk_size=int(os.getenv("CHUNK_SIZE", Settings.chunk_size)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", Settings.chunk_overlap)),
        top_k=int(os.getenv("TOP_K", Settings.top_k)),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", Settings.max_upload_mb)),
        max_documents=int(os.getenv("MAX_DOCUMENTS", Settings.max_documents)),
        api_key=os.getenv("API_KEY") or None,
        allowed_origins=origins,
        tmp_dir=os.getenv("TMP_DIR") or None,
        retrieval_mode=os.getenv("RETRIEVAL_MODE", Settings.retrieval_mode),
        candidate_k=int(os.getenv("CANDIDATE_K", Settings.candidate_k)),
        rrf_k=int(os.getenv("RRF_K", Settings.rrf_k)),
        reranker_model=os.getenv("RERANKER_MODEL", Settings.reranker_model),
    )


@lru_cache
def get_settings() -> Settings:
    return load_settings()

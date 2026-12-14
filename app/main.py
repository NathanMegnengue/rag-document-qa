"""FastAPI application: upload PDFs, then ask questions about a specific document."""

from __future__ import annotations

import logging
import os
import secrets
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.config import RETRIEVAL_MODES, Settings, get_settings
from app.rag import DocumentNotFound, InvalidDocument, RagService, build_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag")

app = FastAPI(title="RAG Document QA API", version="0.3.0")

_settings = get_settings()
if _settings.allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(_settings.allowed_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )


# ---------- schemas ----------
class QuestionIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class SourceOut(BaseModel):
    page: int
    excerpt: str


class AnswerOut(BaseModel):
    answer: str
    found: bool  # False when the document does not contain the answer (sources is then empty)
    sources: list[SourceOut]
    mode: str  # retrieval mode used for this answer
    latency_ms: int  # retrieval + LLM time


class DocumentOut(BaseModel):
    id: str
    filename: str
    pages: int
    chunks: int


# ---------- dependencies ----------
def require_api_key(
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    if settings.api_key and not secrets.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


@lru_cache(maxsize=1)
def _build(settings: Settings) -> RagService:
    return build_service(settings)


def get_service(settings: Settings = Depends(get_settings)) -> RagService:
    try:
        return _build(settings)
    except RuntimeError as exc:  # e.g. missing GROQ_API_KEY
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def llm_http_error(exc: Exception) -> HTTPException:
    """Turn a failure of the LLM call into a precise HTTP error, without leaking internals.

    The full exception is logged by the caller; the client only gets a short, safe message.
    """
    status = getattr(exc, "status_code", None)  # set by the Groq / OpenAI SDK errors
    name = type(exc).__name__
    if status == 429:
        return HTTPException(429, "The language model provider rate limit was reached. Retry soon.")
    if status in (401, 403):
        return HTTPException(502, "The language model provider rejected our credentials.")
    if status in (400, 404):
        return HTTPException(
            502, "The language model provider rejected the request (is the model still available?)."
        )
    if isinstance(exc, ConnectionError | TimeoutError) or "Connection" in name or "Timeout" in name:
        return HTTPException(503, "Could not reach the language model provider.")
    return HTTPException(502, "The language model request failed.")


# ---------- routes ----------
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


_INDEX = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    """The demo web page (a single static HTML file)."""
    return _INDEX.read_text(encoding="utf-8")


@app.get("/config", include_in_schema=False)
def ui_config(settings: Settings = Depends(get_settings)) -> dict:
    """What the page needs to know: which retrieval modes can be tried, is a key required."""
    modes = ["dense", "hybrid"]
    if settings.retrieval_mode == "hybrid_rerank":  # the reranker is only loaded in that mode
        modes.append("hybrid_rerank")
    return {
        "default_mode": settings.retrieval_mode,
        "modes": modes,
        "auth_required": bool(settings.api_key),
    }


@app.post("/documents", response_model=DocumentOut, status_code=201)
def upload_document(
    file: UploadFile = File(...),
    _: None = Depends(require_api_key),
    service: RagService = Depends(get_service),
    settings: Settings = Depends(get_settings),
):
    # The client-supplied name is only kept for display; it is never used as a path.
    filename = os.path.basename(file.filename or "document.pdf")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", dir=settings.tmp_dir, delete=False) as out:
            tmp_path = out.name
            head = file.file.read(5)
            if head != b"%PDF-":
                raise HTTPException(status_code=400, detail="The uploaded file is not a PDF.")
            out.write(head)
            size = len(head)
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large (max {settings.max_upload_mb} MB).",
                    )
                out.write(chunk)
        info = service.ingest(tmp_path, filename)
    except InvalidDocument as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
    return DocumentOut(id=info.id, filename=info.filename, pages=info.pages, chunks=info.chunks)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(_: None = Depends(require_api_key), service: RagService = Depends(get_service)):
    return [DocumentOut(**vars(d)) for d in service.list_documents()]


@app.post("/documents/{doc_id}/ask", response_model=AnswerOut)
def ask(
    doc_id: str,
    body: QuestionIn,
    mode: str | None = None,
    _: None = Depends(require_api_key),
    service: RagService = Depends(get_service),
    settings: Settings = Depends(get_settings),
):
    if mode is not None and mode not in RETRIEVAL_MODES:
        raise HTTPException(status_code=422, detail=f"Unknown mode. Use one of {RETRIEVAL_MODES}.")
    if mode == "hybrid_rerank" and settings.retrieval_mode != "hybrid_rerank":
        raise HTTPException(
            status_code=422,
            detail="The reranker is not loaded: start with RETRIEVAL_MODE=hybrid_rerank.",
        )
    used_mode = mode or settings.retrieval_mode
    started = time.perf_counter()
    try:
        result = service.ask(doc_id, body.question, mode=used_mode)
    except DocumentNotFound as exc:
        raise HTTPException(status_code=404, detail="Unknown document id.") from exc
    except Exception as exc:
        logger.exception("LLM or retrieval failure")
        raise llm_http_error(exc) from exc
    return AnswerOut(
        answer=result.answer,
        found=result.found,
        sources=[SourceOut(page=s.page, excerpt=s.excerpt) for s in result.sources],
        mode=used_mode,
        latency_ms=round((time.perf_counter() - started) * 1000),
    )


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(
    doc_id: str, _: None = Depends(require_api_key), service: RagService = Depends(get_service)
):
    try:
        service.delete(doc_id)
    except DocumentNotFound as exc:
        raise HTTPException(status_code=404, detail="Unknown document id.") from exc

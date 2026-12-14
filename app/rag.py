"""RAG service: one index per uploaded document, three retrieval strategies.

dense          : FAISS similarity search only.
hybrid         : FAISS + BM25, merged with Reciprocal Rank Fusion (RRF).
hybrid_rerank  : hybrid candidates, re-scored by a cross-encoder, best `top_k` kept.

Answers come with the sources the model says it used. When the document does not contain the
answer, the model says so in the language of the question and no sources are returned.
"""

from __future__ import annotations

import re
import threading
import unicodedata
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import pypdfium2 as pdfium
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from app.config import RETRIEVAL_MODES, Settings

# Used when the model refuses without giving an explanation.
NOT_FOUND_ANSWER = "I could not find this in the document."

# A reranker takes (question, candidate chunks) and returns one relevance score per chunk.
Reranker = Callable[[str, list[Document]], list[float]]

PROMPT = """You answer questions about a single PDF document.
Use ONLY the numbered passages below. Do not use outside knowledge.
Answer in the same language as the question.

If the passages do not contain the answer, write the single word NOT_FOUND on the first line, then
one short sentence, in the language of the question, saying that the document does not contain
this information. Add nothing else.

Otherwise, answer the question in one complete sentence that restates what was asked
(for example: 'The headquarters are in Lyon.'), not a bare value. Then, on a new final
line, write USED: followed by the numbers of
the passages you actually relied on, separated by commas (for example: USED: 1,3).

Passages:
{context}

Question: {question}"""


class DocumentNotFound(Exception):
    """No document with this id (never uploaded, deleted, or evicted)."""


class InvalidDocument(Exception):
    """The PDF is unreadable or contains no extractable text."""


@dataclass(frozen=True)
class Source:
    page: int  # 1-based
    excerpt: str


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    filename: str
    pages: int
    chunks: int


@dataclass(frozen=True)
class Answer:
    answer: str
    found: bool
    sources: list[Source]


@dataclass(frozen=True)
class ParsedOutput:
    found: bool
    text: str
    used: list[int] | None  # 1-based passage numbers; None = the model did not say


@dataclass
class _Indexed:
    info: DocumentInfo
    store: FAISS  # dense index
    chunks: list[Document]  # same chunks, in the order BM25 knows them
    bm25: BM25Okapi  # lexical index


_NOT_FOUND_RE = re.compile(r"^\W*NOT_FOUND\b[\s:.\-–—*]*", re.IGNORECASE)
_USED_RE = re.compile(r"(?:^|\n)[ \t*]*USED[ \t*]*:[ \t]*([^\n]*?)[ \t*]*\s*$", re.IGNORECASE)


def parse_model_output(raw: str, n_passages: int) -> ParsedOutput:
    """Split the model's raw text into: found or not, the answer, and the passages it used."""
    text = raw.strip()
    marker = _NOT_FOUND_RE.match(text)
    if marker or text.lower().rstrip(".") == NOT_FOUND_ANSWER.lower().rstrip("."):
        explanation = text[marker.end() :].strip() if marker else ""
        return ParsedOutput(found=False, text=explanation or NOT_FOUND_ANSWER, used=[])

    used = None
    tail = _USED_RE.search(text)
    if tail:
        text = text[: tail.start()].rstrip()
        numbers = {int(n) for n in re.findall(r"\d+", tail.group(1))}
        used = sorted(n for n in numbers if 1 <= n <= n_passages) or None
    if not text:
        return ParsedOutput(found=False, text=NOT_FOUND_ANSWER, used=[])
    return ParsedOutput(found=True, text=text, used=used)


# ---------- PDF text extraction ----------
_PDFIUM_LOCK = threading.Lock()  # pdfium is not thread-safe and uploads run in a thread pool


def clean_text(text: str) -> str:
    """Rejoin words split at line ends (pdfium marks them U+FFFE) and collapse whitespace."""
    return " ".join(text.replace("\ufffe", "").split())


def extract_pages(pdf_path: str) -> list[str]:
    """Clean text of every page. pdfium reads justified text correctly, where pypdf spelled
    some pages letter by letter and split words ("action s", "i l")."""
    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(pdf_path)
        try:
            return [clean_text(pdf[i].get_textpage().get_text_range()) for i in range(len(pdf))]
        finally:
            pdf.close()


# ---------- lexical search + fusion helpers ----------
def tokenize(text: str) -> list[str]:
    """Lowercase, remove accents, split into words: "Télétravail 3J" -> ["teletravail", "3j"]."""
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return re.findall(r"\w+", folded)


def _key(doc: Document) -> tuple:
    """Identity of a chunk, so the same chunk found by two searches is merged."""
    return (doc.metadata.get("page"), doc.page_content)


def rrf_fuse(rankings: list[list[Document]], k: int = 60) -> list[Document]:
    """Reciprocal Rank Fusion: each list gives 1/(k+rank) to its chunks; sum, then sort."""
    scores: dict[tuple, float] = {}
    docs: dict[tuple, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = _key(doc)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return [docs[key] for key in sorted(scores, key=scores.__getitem__, reverse=True)]


class RagService:
    """Holds the indexes in memory. `embeddings`, `llm` and `reranker` are injected (testable)."""

    def __init__(self, embeddings, llm, settings: Settings, reranker: Reranker | None = None):
        self._embeddings = embeddings
        self._settings = settings
        self._reranker = reranker
        self._check_mode(settings.retrieval_mode)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        )
        self._chain = ChatPromptTemplate.from_template(PROMPT) | llm | StrOutputParser()
        self._docs: OrderedDict[str, _Indexed] = OrderedDict()
        self._lock = threading.Lock()

    def _check_mode(self, mode: str) -> None:
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}. Choose from {RETRIEVAL_MODES}.")
        if mode == "hybrid_rerank" and self._reranker is None:
            raise ValueError("Mode 'hybrid_rerank' needs a reranker (see build_reranker).")

    def ingest(self, pdf_path: str, filename: str) -> DocumentInfo:
        try:
            pages = [
                Document(page_content=text, metadata={"page": i})
                for i, text in enumerate(extract_pages(pdf_path))
            ]
        except Exception as exc:  # the PDF library raises many different error types
            raise InvalidDocument("This file could not be read as a PDF.") from exc

        chunks = [c for c in self._splitter.split_documents(pages) if c.page_content.strip()]
        if not chunks:
            raise InvalidDocument("This PDF has no extractable text (scanned document?).")

        store = FAISS.from_documents(chunks, self._embeddings)
        bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])
        info = DocumentInfo(
            id=uuid.uuid4().hex, filename=filename, pages=len(pages), chunks=len(chunks)
        )
        with self._lock:
            self._docs[info.id] = _Indexed(info, store, chunks, bm25)
            while len(self._docs) > self._settings.max_documents:
                self._docs.popitem(last=False)  # evict the oldest document
        return info

    def _bm25_search(self, item: _Indexed, question: str, n: int) -> list[Document]:
        """The `n` best BM25 chunks (shared rare words); zero-score chunks are dropped."""
        scores = item.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:n]
        return [item.chunks[i] for i in order if scores[i] > 0]

    def retrieve(
        self, doc_id: str, question: str, *, mode: str | None = None, k: int | None = None
    ) -> list[Document]:
        """The best `k` chunks for the question (no LLM call); `mode` / `k` override settings."""
        mode = mode or self._settings.retrieval_mode
        self._check_mode(mode)
        k = k or self._settings.top_k
        with self._lock:
            item = self._docs.get(doc_id)
            if item is None:
                raise DocumentNotFound(doc_id)
            self._docs.move_to_end(doc_id)

        if mode == "dense":
            return item.store.similarity_search(question, k=k)

        pool = max(self._settings.candidate_k, k)
        dense = item.store.similarity_search(question, k=pool)
        sparse = self._bm25_search(item, question, pool)
        fused = rrf_fuse([dense, sparse], self._settings.rrf_k)[:pool]
        if mode == "hybrid":
            return fused[:k]

        scores = self._reranker(question, fused)  # type: ignore[misc]
        ranked = sorted(range(len(fused)), key=lambda i: (-scores[i], i))
        return [fused[i] for i in ranked[:k]]

    def ask(self, doc_id: str, question: str, *, mode: str | None = None) -> Answer:
        hits = self.retrieve(doc_id, question, mode=mode)
        context = "\n\n".join(
            f"[{i}] (page {page_of(d)}) {d.page_content}" for i, d in enumerate(hits, start=1)
        )
        raw = self._chain.invoke({"context": context, "question": question})
        parsed = parse_model_output(raw, len(hits))

        if not parsed.found:
            chosen: list[Document] = []
        elif parsed.used is None:
            chosen = hits  # the model did not say which passages it used: show them all
        else:
            chosen = [hits[n - 1] for n in parsed.used]
        sources = [Source(page=page_of(d), excerpt=d.page_content[:200]) for d in chosen]
        return Answer(answer=parsed.text, found=parsed.found, sources=sources)

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            return [item.info for item in self._docs.values()]

    def delete(self, doc_id: str) -> None:
        with self._lock:
            if self._docs.pop(doc_id, None) is None:
                raise DocumentNotFound(doc_id)


def page_of(doc: Document) -> int:
    """1-based page number of a chunk."""
    return int(doc.metadata.get("page", 0)) + 1


def build_reranker(settings: Settings) -> Reranker | None:
    """Load the cross-encoder, only if the mode needs it (it is a heavy model)."""
    if settings.retrieval_mode != "hybrid_rerank":
        return None
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(settings.reranker_model)

    def rerank(question: str, docs: list[Document]) -> list[float]:
        scores = model.predict([(question, d.page_content) for d in docs])
        return [float(s) for s in scores]

    return rerank


def build_service(settings: Settings) -> RagService:
    """Create the real service. Heavy imports are done here, not at module import time."""
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and fill it in.")
    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings

    llm = ChatGroq(api_key=settings.groq_api_key, model=settings.llm_model, temperature=0)
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return RagService(embeddings, llm, settings, reranker=build_reranker(settings))

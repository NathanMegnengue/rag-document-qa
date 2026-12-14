"""Tests of the retrieval strategies (fake embeddings / fake reranker, no model download)."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings
from app.rag import RagService, rrf_fuse, tokenize
from tests.conftest import make_pdf

PAGES = [
    "Taxi fares are reimbursed only when no public transport exists",
    "Report any concern to ethics@bluefern.example at any time",
    "Annual paid leave is twenty seven days for every employee",
    "Laptops are encrypted and replaced every three years",
]


def doc(text: str) -> Document:
    return Document(page_content=text, metadata={"page": 0})


def make_service(mode: str, reranker=None, k: int = 2) -> RagService:
    settings = Settings(top_k=k, retrieval_mode=mode)
    return RagService(
        DeterministicFakeEmbedding(size=32),
        FakeListChatModel(responses=["x"]),
        settings,
        reranker=reranker,
    )


def ingest(service: RagService, tmp_path) -> str:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(make_pdf(PAGES))
    return service.ingest(str(pdf), "doc.pdf").id


def test_tokenize_lowercases_and_strips_accents():
    assert tokenize("Télétravail: 3 JOURS") == ["teletravail", "3", "jours"]


def test_rrf_rewards_chunks_found_by_both_searches():
    a, b, c = doc("a"), doc("b"), doc("c")
    fused = rrf_fuse([[a, b], [c, b]], k=60)
    assert fused[0].page_content == "b"
    assert len(fused) == 3  # no duplicates


def test_bm25_finds_an_exact_token(tmp_path):
    service = make_service("hybrid")
    doc_id = ingest(service, tmp_path)
    hits = service._bm25_search(service._docs[doc_id], "ethics@bluefern.example", 1)
    assert "ethics" in hits[0].page_content


def test_bm25_returns_nothing_without_common_words(tmp_path):
    service = make_service("hybrid")
    doc_id = ingest(service, tmp_path)
    assert service._bm25_search(service._docs[doc_id], "zzzz qqqq", 3) == []


def test_retrieve_respects_k_in_every_mode(tmp_path):
    service = make_service("hybrid", reranker=lambda q, docs: [0.0] * len(docs))
    doc_id = ingest(service, tmp_path)
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        assert len(service.retrieve(doc_id, "taxi", mode=mode, k=1)) == 1


def test_reranker_decides_the_final_order(tmp_path):
    def prefers_taxi(question, docs):
        return [1.0 if "Taxi" in d.page_content else 0.0 for d in docs]

    service = make_service("hybrid_rerank", reranker=prefers_taxi, k=1)
    doc_id = ingest(service, tmp_path)
    assert "Taxi" in service.retrieve(doc_id, "anything at all")[0].page_content


def test_rerank_mode_without_reranker_is_refused():
    with pytest.raises(ValueError):
        make_service("hybrid_rerank")


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        make_service("magic")


def test_mode_override_cannot_bypass_the_reranker_check(tmp_path):
    service = make_service("hybrid")
    doc_id = ingest(service, tmp_path)
    with pytest.raises(ValueError):
        service.retrieve(doc_id, "taxi", mode="hybrid_rerank")

"""Compare dense / hybrid / hybrid_rerank on the handbook (retrieval only, no LLM call).

    python -m evaluation.compare
    python -m evaluation.compare --k 5 --out evaluation/RESULTS-compare.md

For each answerable question we look at the rank of the first retrieved chunk that contains the
evidence sentence. No API key needed: only the local embedding model and the reranker are used.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import RETRIEVAL_MODES, get_settings
from app.rag import RagService, build_reranker
from evaluation.run import HANDBOOK, load_questions

HERE = Path(__file__).parent


def _norm(text: str) -> str:
    return " ".join(text.split())


def first_rank(evidence: str, docs) -> int | None:
    """1-based position of the first chunk containing the evidence, None if absent."""
    needle = _norm(evidence)
    for position, d in enumerate(docs, start=1):
        if needle in _norm(d.page_content):
            return position
    return None


def hit_at(ranks: list[int | None], n: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= n) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, default=5, help="how many chunks to retrieve")
    parser.add_argument("--out", type=Path, default=HERE / "RESULTS-compare.md")
    parser.add_argument("--pdf", type=Path, default=HANDBOOK, help="document to index")
    parser.add_argument("--questions", type=Path, help="questions JSON (default: handbook)")
    args = parser.parse_args(argv)

    # hybrid_rerank forces the reranker to be loaded, so the 3 modes can be tested on one service.
    settings = dataclasses.replace(get_settings(), retrieval_mode="hybrid_rerank")
    service = RagService(
        HuggingFaceEmbeddings(model_name=settings.embedding_model),
        FakeListChatModel(responses=["unused"]),
        settings,
        reranker=build_reranker(settings),
    )
    doc_id = service.ingest(str(args.pdf), args.pdf.name).id
    all_questions = load_questions(args.questions) if args.questions else load_questions()
    questions = [q for q in all_questions if q["answerable"]]

    for mode in RETRIEVAL_MODES:  # warm-up: the first call of a model is always slower
        service.retrieve(doc_id, questions[0]["question"], mode=mode, k=args.k)

    ranks: dict[str, list[int | None]] = {m: [] for m in RETRIEVAL_MODES}
    millis: dict[str, list[float]] = {m: [] for m in RETRIEVAL_MODES}
    for q in questions:
        for mode in RETRIEVAL_MODES:
            start = time.perf_counter()
            docs = service.retrieve(doc_id, q["question"], mode=mode, k=args.k)
            millis[mode].append((time.perf_counter() - start) * 1000)
            ranks[mode].append(first_rank(q["evidence"], docs))

    lines = [
        "# Retrieval comparison (no LLM)",
        "",
        f"- Date (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
        f"- Document: `{args.pdf.name}`",
        f"- {len(questions)} answerable questions, k={args.k}, candidate_k={settings.candidate_k}",
        f"- Embeddings: `{settings.embedding_model}`",
        f"- Reranker: `{settings.reranker_model}`",
        "",
        "| Mode | hit@1 | hit@3 | hit@5 | MRR | Latency (ms/question) |",
        "|---|---|---|---|---|---|",
    ]
    for mode in RETRIEVAL_MODES:
        r = ranks[mode]
        lines.append(
            f"| {mode} | {hit_at(r, 1):.0%} | {hit_at(r, 3):.0%} | {hit_at(r, 5):.0%} "
            f"| {mrr(r):.3f} | {sum(millis[mode]) / len(millis[mode]):.0f} |"
        )
    lines += [
        "",
        "Rank of the chunk containing the evidence (- = not retrieved).",
        "",
        "| Id | Question | " + " | ".join(RETRIEVAL_MODES) + " |",
        "|---|---|" + "---|" * len(RETRIEVAL_MODES),
    ]
    for i, q in enumerate(questions):
        cells = " | ".join(str(ranks[m][i] or "-") for m in RETRIEVAL_MODES)
        lines.append(f"| {q['id']} | {q['question']} | {cells} |")

    report = "\n".join(lines) + "\n"
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

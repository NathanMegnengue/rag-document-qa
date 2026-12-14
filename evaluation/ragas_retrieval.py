"""RAGAS retrieval metrics (context recall / precision) for dense, hybrid, hybrid_rerank.

Cheap and resumable: no answer generation, and every judged (question, chunks, reference) is
cached in evaluation/ragas_cache.json, so a rerun only pays for what is still missing.

    python -m evaluation.ragas_retrieval --seed evaluation/RAGAS-dense.csv \
        evaluation/RAGAS-hybrid.csv
    python -m evaluation.ragas_retrieval --modes hybrid_rerank
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall

from app.config import RETRIEVAL_MODES, get_settings
from app.rag import RagService, build_reranker
from evaluation.run import HANDBOOK, load_questions

HERE = Path(__file__).parent
CACHE = HERE / "ragas_cache.json"
DEFAULT_JUDGE = "qwen/qwen3.8-27b"
RECALL = "context_recall"
PRECISION = "llm_context_precision_with_reference"


def cache_key(judge: str, question: str, contexts: list[str], reference: str) -> str:
    """Same judge + same question + same chunks (same order) + same reference = same score."""
    payload = json.dumps([judge, question, contexts, reference], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_cache() -> dict:
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def save_cache(cache: dict) -> None:
    CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")


def seed_cache(cache: dict, judge: str, csv_path: str) -> int:
    """Reuse the scores of an earlier RAGAS run (CSV written by ragas_eval.py)."""
    df = pd.read_csv(csv_path)
    added = 0
    for _, row in df.iterrows():
        try:
            contexts = ast.literal_eval(row["retrieved_contexts"])
        except (ValueError, SyntaxError):
            continue
        entry = cache.setdefault(
            cache_key(judge, row["user_input"], contexts, row["reference"]), {}
        )
        for column in (RECALL, PRECISION):
            if column in df.columns and pd.notna(row[column]) and column not in entry:
                entry[column] = float(row[column])
                added += 1
    return added


def judge_missing(cache: dict, llm, items: dict, metric, column: str) -> None:
    """Score only the samples that have no `column` in the cache yet."""
    todo = {k: s for k, s in items.items() if column not in cache.get(k, {})}
    if not todo:
        print(f"{column}: nothing to judge (all cached)")
        return
    print(f"{column}: judging {len(todo)} sample(s)")
    result = evaluate(
        dataset=EvaluationDataset.from_list(list(todo.values())),
        metrics=[metric],
        llm=llm,
        run_config=RunConfig(max_workers=2, timeout=300),
    )
    scores = result.to_pandas().select_dtypes("number").iloc[:, 0]
    for key, value in zip(todo, scores, strict=True):
        if pd.notna(value):  # failed jobs stay missing and are retried at the next run
            cache.setdefault(key, {})[column] = float(value)


def mean_or_na(values: list[float]) -> str:
    return f"{sum(values) / len(values):.3f}" if values else "n/a"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--modes", nargs="+", default=list(RETRIEVAL_MODES), choices=RETRIEVAL_MODES
    )
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", DEFAULT_JUDGE))
    parser.add_argument("--seed", nargs="*", default=[], help="earlier RAGAS CSVs to reuse")
    parser.add_argument("--out", type=Path, default=HERE / "RESULTS-ragas-retrieval.md")
    args = parser.parse_args(argv)

    cache = load_cache()
    for path in args.seed:
        print(f"seeded {seed_cache(cache, args.judge_model, path)} score(s) from {path}")
    save_cache(cache)

    # hybrid_rerank forces the reranker to load, so the 3 modes share one service.
    settings = dataclasses.replace(get_settings(), retrieval_mode="hybrid_rerank")
    service = RagService(
        HuggingFaceEmbeddings(model_name=settings.embedding_model),
        FakeListChatModel(responses=["unused"]),
        settings,
        reranker=build_reranker(settings),
    )
    doc_id = service.ingest(str(HANDBOOK), HANDBOOK.name).id
    questions = [q for q in load_questions() if q["answerable"]]

    keys: dict[str, list[str]] = {}
    items: dict[str, dict] = {}
    for mode in args.modes:
        keys[mode] = []
        for q in questions:
            contexts = [d.page_content for d in service.retrieve(doc_id, q["question"], mode=mode)]
            key = cache_key(args.judge_model, q["question"], contexts, q["reference"])
            keys[mode].append(key)
            items[key] = {
                "user_input": q["question"],
                "retrieved_contexts": contexts,
                "reference": q["reference"],
            }

    llm = LangchainLLMWrapper(
        ChatGroq(api_key=settings.groq_api_key, model=args.judge_model, temperature=0)
    )
    judge_missing(cache, llm, items, LLMContextRecall(), RECALL)
    save_cache(cache)
    judge_missing(cache, llm, items, LLMContextPrecisionWithReference(), PRECISION)
    save_cache(cache)

    n = len(questions)
    lines = [
        "# RAGAS retrieval metrics",
        "",
        f"- Judge: `{args.judge_model}` | Reranker: `{settings.reranker_model}`",
        f"- {n} answerable questions, top_k={settings.top_k}",
        "",
        "| Mode | context_recall | context_precision | questions scored (recall / precision) |",
        "|---|---|---|---|",
    ]
    incomplete = False
    for mode in args.modes:
        rec = [cache[k][RECALL] for k in keys[mode] if RECALL in cache.get(k, {})]
        pre = [cache[k][PRECISION] for k in keys[mode] if PRECISION in cache.get(k, {})]
        incomplete |= len(rec) < n or len(pre) < n
        lines.append(
            f"| {mode} | {mean_or_na(rec)} | {mean_or_na(pre)} | {len(rec)}/{n} / {len(pre)}/{n} |"
        )
    if incomplete:
        lines += ["", "INCOMPLETE: some jobs failed. Rerun later; cached scores are kept."]
    report = "\n".join(lines) + "\n"
    args.out.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

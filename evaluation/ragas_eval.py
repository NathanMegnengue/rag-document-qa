"""RAGAS evaluation: dense vs hybrid vs hybrid_rerank, judged by a model other than the generator.

    python -m evaluation.ragas_eval --limit 6      # quick try (6 questions)
    python -m evaluation.ragas_eval                # full run (needs GROQ_API_KEY)
    python -m evaluation.ragas_eval --judge-model qwen/qwen3.8-27b

Metrics (all in 0..1, higher is better):
  context_precision : are the relevant chunks ranked first?        (retrieval ranking)
  context_recall    : do the chunks contain what the reference says? (retrieval coverage)
  faithfulness      : is the answer supported by the chunks?        (no hallucination)
  answer_relevancy  : does the answer address the question?         (generation)
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

from app.config import RETRIEVAL_MODES, get_settings
from app.rag import build_service
from evaluation.run import HANDBOOK, load_questions

HERE = Path(__file__).parent
DEFAULT_JUDGE = "qwen/qwen3.8-27b"


def build_samples(
    service, doc_id: str, questions: list[dict], mode: str, delay: float
) -> list[dict]:
    """One RAGAS sample per question: what the user asked, what was retrieved, what was answered."""
    samples = []
    for q in questions:
        hits = service.retrieve(doc_id, q["question"], mode=mode)
        answer = service.ask(doc_id, q["question"], mode=mode)
        samples.append(
            {
                "user_input": q["question"],
                "retrieved_contexts": [d.page_content for d in hits],
                "response": answer.answer,
                "reference": q["reference"],
            }
        )
        time.sleep(delay)  # stay under the provider's rate limit
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", DEFAULT_JUDGE))
    parser.add_argument("--limit", type=int, help="only the first N answerable questions")
    parser.add_argument(
        "--modes", nargs="+", default=list(RETRIEVAL_MODES), choices=RETRIEVAL_MODES
    )
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between LLM calls")
    parser.add_argument("--out", type=Path, default=HERE / "RESULTS-ragas.md")
    parser.add_argument(
        "--metrics",
        choices=("all", "retrieval"),
        default="all",
        help="retrieval = only context precision and recall (cheaper)",
    )
    args = parser.parse_args(argv)

    settings = dataclasses.replace(get_settings(), retrieval_mode="hybrid_rerank")
    if args.judge_model == settings.llm_model:
        print("WARNING: judge == generator, scores will be biased (self-preference).")

    service = build_service(settings)  # loads the reranker too
    doc_id = service.ingest(str(HANDBOOK), HANDBOOK.name).id
    questions = [q for q in load_questions() if q["answerable"]][: args.limit]

    judge = LangchainLLMWrapper(
        ChatGroq(api_key=settings.groq_api_key, model=args.judge_model, temperature=0)
    )
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=settings.embedding_model)
    )
    # strictness=1: Groq refuses requests that ask for several completions at once (n > 1).
    metrics = [
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        Faithfulness(),
        ResponseRelevancy(strictness=1),
    ]
    if args.metrics == "retrieval":
        metrics = metrics[:2]  # context precision + context recall only

    means: dict[str, dict[str, float]] = {}
    for mode in args.modes:
        print(f"\n=== {mode} ===")
        samples = build_samples(service, doc_id, questions, mode, args.delay)
        result = evaluate(
            dataset=EvaluationDataset.from_list(samples),
            metrics=metrics,
            llm=judge,
            embeddings=embeddings,
            run_config=RunConfig(max_workers=2, timeout=180),
        )
        df = result.to_pandas()
        df.to_csv(HERE / f"RAGAS-{mode}.csv", index=False)
        means[mode] = df.select_dtypes("number").mean().to_dict()

    columns = sorted({c for m in means.values() for c in m})
    lines = [
        "# RAGAS results",
        "",
        f"- Date (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
        f"- Generator: `{settings.llm_model}` | Judge: `{args.judge_model}`",
        f"- Embeddings: `{settings.embedding_model}` | Reranker: `{settings.reranker_model}`",
        f"- {len(questions)} answerable questions, top_k={settings.top_k}",
        "",
        "| Mode | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for mode, scores in means.items():
        lines.append(
            f"| {mode} | "
            + " | ".join(f"{scores.get(c, float('nan')):.3f}" for c in columns)
            + " |"
        )
    lines += [
        "",
        "Small sample, LLM judge: read these numbers as indicative, not as a benchmark.",
        "",
    ]
    report = "\n".join(lines)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

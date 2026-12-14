# RAGAS results

- Date (UTC): 2026-12-14 08:21
- Generator: `openai/gpt-oss-120b` | Judge: `qwen/qwen3.8-27b`
- Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
- 25 answerable questions, top_k=3

| Mode | context_recall | llm_context_precision_with_reference |
|---|---|---|
| hybrid | 0.889 | 0.900 |

Small sample, LLM judge: read these numbers as indicative, not as a benchmark.

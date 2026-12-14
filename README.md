# RAG Document QA

A small REST API, with a one-page demo UI, to ask questions about PDF documents. You upload a PDF,
get a document id, and ask questions about that document. Every answer comes with the pages it was
based on, and when the document does not contain the answer the API says so instead of guessing.

Built with FastAPI, LangChain, FAISS, BM25, `sentence-transformers` (embeddings and a cross-encoder
reranker) and an open-weight LLM (`openai/gpt-oss-120b` by default, through the Groq API).

> **Status: a tested and evaluated prototype.** The API is isolated per document, validates
> uploads, has automated tests, CI, and an evaluation harness. It is **not** a hardened
> production service: see [Limitations](#limitations).

## How it works

```text
POST /documents  (PDF)
   -> check it is a PDF and under the size limit
   -> extract text per page (pypdfium2, cleaned)
   -> split into chunks (500 characters, 50 overlap)
   -> index each document twice: dense (multilingual embeddings -> FAISS) and lexical (BM25)

POST /documents/{id}/ask  {"question": "..."}      optional: ?mode=dense|hybrid|hybrid_rerank
   -> retrieve the best 3 chunks of that document (see retrieval modes)
   -> prompt the LLM with the numbered chunks; it must answer only from them,
      in one sentence, in the language of the question
   -> the model reports which chunks it used (or NOT_FOUND)
   -> return the answer, a `found` flag, the retrieval mode, the latency and the sources used
```

If the answer is not in the retrieved text, the model is instructed to answer `NOT_FOUND`; the API
then returns `"found": false` with a short explanation and no sources. These are prompt
instructions, not guarantees: see the [evaluation](#evaluation) for measured behaviour.

### Retrieval modes

| Mode | How it works |
|---|---|
| `dense` | similarity search on multilingual embeddings (FAISS) |
| `hybrid` | dense + BM25 (exact words), both top 20, merged with Reciprocal Rank Fusion |
| `hybrid_rerank` (default) | the 20 hybrid candidates are re-scored by a cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`), the best 3 are kept |

## Demo UI

Open http://127.0.0.1:8000 : drop a PDF, ask a question, or use **Comparer les modes** to see the
three retrieval strategies side by side (answer, latency, cited passages).

## Quick start

```bash
git clone https://github.com/NathanMegnengue/rag-document-qa.git
cd rag-document-qa
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then put your GROQ_API_KEY in it
uvicorn app.main:app --reload
```

The first request that needs the models downloads the embedding model and the reranker (about
0.5 GB in total), so it is slow once. Interactive API docs: http://127.0.0.1:8000/docs

With Docker:

```bash
docker build -t rag-document-qa .
docker run --rm -p 8000:8000 --env-file .env rag-document-qa
```

## API

```bash
# 1. Upload a PDF -> returns an id
curl -X POST http://127.0.0.1:8000/documents -F "file=@report.pdf"
# {"id":"3f2a...","filename":"report.pdf","pages":12,"chunks":58}

# 2. Ask a question about that document
curl -X POST "http://127.0.0.1:8000/documents/3f2a.../ask?mode=hybrid_rerank" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main conclusions?"}'
# {"answer":"...","found":true,"sources":[{"page":4,"excerpt":"..."}],
#  "mode":"hybrid_rerank","latency_ms":1830}
```

| Endpoint | Purpose | Errors |
|---|---|---|
| `GET /` | demo page | |
| `GET /health` | liveness check | |
| `POST /documents` | upload and index a PDF | 400 not a PDF, 413 too large, 422 unreadable or no text |
| `GET /documents` | list indexed documents | |
| `POST /documents/{id}/ask` | ask a question (`?mode=` overrides the retrieval mode) | 404 unknown id, 422 empty question or unavailable mode, 429 provider rate limit, 502 provider error, 503 provider unreachable |
| `DELETE /documents/{id}` | remove a document | 404 unknown id |

Provider errors are reported with a short, safe message; the full exception goes to the server log.

## Configuration

Environment variables (or `.env`, see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | none (required) | Groq API key |
| `API_KEY` | unset | if set, clients must send `X-API-Key` (except on `/health`) |
| `ALLOWED_ORIGINS` | empty | comma-separated CORS origins; empty means CORS disabled |
| `MAX_UPLOAD_MB`, `MAX_DOCUMENTS` | 20, 20 | upload size limit; documents kept in memory (oldest evicted) |
| `LLM_MODEL`, `EMBEDDING_MODEL` | `openai/gpt-oss-120b`, `paraphrase-multilingual-MiniLM-L12-v2` | models used |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` | 500, 50, 3 | chunking and retrieval settings |
| `RETRIEVAL_MODE` | `hybrid_rerank` | `dense`, `hybrid` or `hybrid_rerank` |
| `CANDIDATE_K`, `RRF_K` | 20, 60 | candidates per search before fusion/reranking; RRF constant |
| `RERANKER_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | multilingual cross-encoder |
| `TMP_DIR` | system temp | where uploads are written temporarily |

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && pytest
```

The 55 tests use a fake LLM, fake embeddings and a fake reranker, so they run in seconds with no API
key and no model download. They cover document isolation, upload validation (type, size, corrupt
files, hostile file names), temp-file cleanup, error codes (including provider failures), parsing
of the model output, the three retrieval modes (BM25, RRF fusion, reranking order), the demo page,
the eviction limit, the API key, and the evaluation dataset itself. They do not test the quality of
real answers: that is the job of the evaluation below. GitHub Actions runs the same checks on every
push.

## Evaluation

All numbers below are small-sample and indicative. `evaluation/` contains:

- `handbook.pdf`: a fictional 8-page employee handbook (generated by `make_handbook.py`, so free of
  any copyright) and `questions.json` (25 answerable and 4 unanswerable questions, French and
  English, with the expected facts and a reference answer).
- `prince_questions.json`: 15 answerable and 3 unanswerable questions about a real book (Machiavelli,
  *Le Prince*, 119 pages, French). The PDF is **not distributed** (edition and rights), and the
  page numbers refer to my copy, so this set is not reproducible with another edition.

```bash
python -m evaluation.compare                       # rank of the right chunk per mode, no LLM, no API key
python -m evaluation.compare --pdf samples_local/le-prince.pdf --questions evaluation/prince_questions.json
python -m evaluation.run                           # end-to-end answers (needs GROQ_API_KEY)
python -m evaluation.ragas_eval --limit 6          # RAGAS, judged by a different model than the generator
```

### Retrieval on the handbook (25 questions, k=5)

| Mode | hit@1 | hit@3 | hit@5 | MRR | Latency / question |
|---|---|---|---|---|---|
| dense | 88% | 92% | 92% | 0.900 | ~50 ms |
| hybrid | 88% | 92% | 96% | 0.908 | ~40 ms |
| hybrid_rerank | **100%** | **100%** | **100%** | **1.000** | ~1 s |

hit@k: the first retrieved chunk containing the answer sentence is in the top k. MRR: mean of
1/rank. The reranker recovers the chunks that dense search misses (for example "Combien d'employés
compte l'entreprise ?"). On a first run (before the PDF extraction change below), the larger
`bge-reranker-v2-m3` gave the same 100% as the default reranker at ~11 s per question instead of
~0.9 s, so the lighter model is the default.

### Retrieval on a real book (*Le Prince*, 15 questions, k=5)

| Mode | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| dense | 40% | 47% | 67% | 0.477 |
| hybrid | 60% | 67% | 73% | 0.636 |
| hybrid_rerank | 60% | 80% | 87% | 0.694 |

- Hybrid search clearly helps here, while it brought nothing on the handbook.
- The reranker is the best at the depth the API uses (top 3), but not on every question.
- Switching PDF extraction from pypdf (which spelled 16 pages letter by letter and split words) to
  pypdfium2 plus cleaning raised hit@5 from 47/67/73% to 67/73/87% (dense/hybrid/rerank). It also
  shifted chunk boundaries, so the gain cannot be attributed to a single cause.
- One question = 6.7 points: read these as trends.
- Two questions are missed by all modes. One (the means of acquiring a principality, chapter I)
  is a chunking failure: the 500-character split separated the paragraph's title from its answer,
  and the title chunk is the one retrieved. The other (an example of an entirely new principality)
  is probably an ambiguous question: many chapters discuss new principalities.
- The table of contents of the book shows up in the top 5 for title-like questions.

### End-to-end answers on the handbook (top 3, regex-checked facts)

| Mode | Answer accuracy | False refusals | Correct refusals | Source precision |
|---|---|---|---|---|
| dense | 92% | 8% | 100% | 100% |
| hybrid | 92% | 8% | 100% | 100% |
| hybrid_rerank | 100% | 0% | 100% | 100% |

Measured before the extraction change. A correct answer worded unexpectedly counts as a miss.

### RAGAS (dense mode only)

Judge `qwen/qwen3.8-27b`, generator `openai/gpt-oss-120b` (a different model family, to avoid
self-preference): context recall 0.96, context precision 0.90, faithfulness 1.00, answer
relevancy 0.83 (2 of 100 judge calls timed out and are excluded from the means). The metric
penalises one-word answers, so the prompt asks for a full sentence. RAGAS was **not** completed for
`hybrid` and `hybrid_rerank`: the judge's free daily token quota ran out.
`evaluation/ragas_retrieval.py` caches judgments and can finish the job.

### Embedding model choice (original 21-question set, dense, top 3)

| | all-MiniLM-L6-v2 | paraphrase-multilingual-MiniLM-L12-v2 (default) |
|---|---|---|
| Retrieval hit rate (chunk contains the evidence) | 71% | 88% |
| Answer accuracy | 71% | 88% |
| False refusals | 29% | 12% |
| Correct refusals | 100% | 100% |

The multilingual model is the default: the whole gain is on the French questions.

## Limitations

- **Indexes live in memory.** Restarting the server loses them. Persisting to disk is next.
- **Text PDFs only.** Scanned documents without a text layer are rejected (no OCR).
- **Small evaluation.** One fictional document and one book with 15 questions; the book PDF is not
  distributed; RAGAS is incomplete for two modes.
- **Fixed-size chunks.** A 500-character split can separate a heading from its content.
- **Questions spanning several chapters** are only partly answered with 3 passages.
- **Reranker latency.** About 1 to 2 s per question on a CPU.
- **Basic protection only.** One optional shared API key, no per-user accounts, no rate limiting.
- **Single process.** The in-memory store is not shared between workers or machines; PDF text
  extraction (pdfium, not thread-safe) is serialised with a lock.
- `langchain-community` (used for the FAISS wrapper) is being sunset upstream; the vector store
  will need to move to a maintained integration.

## Roadmap

1. Structure-aware chunking (keep headings with their text, split on sentences) and removal of
   table-of-contents pages, then re-measure on the book.
2. Persist indexes to disk and reload them at startup.
3. Query decomposition or a larger `TOP_K` for questions spanning several chapters.
4. Streaming answers and conversation history.

## Author

Didier Nathan Megnengue Akono, AI Engineer.
[LinkedIn](https://linkedin.com/in/NathanMegnengue) · [GitHub](https://github.com/NathanMegnengue)

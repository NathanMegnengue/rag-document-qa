# Retrieval comparison (no LLM)

- Date (UTC): 2026-12-14 09:53
- Document: `le-prince.pdf`
- 15 answerable questions, k=5, candidate_k=20
- Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

| Mode | hit@1 | hit@3 | hit@5 | MRR | Latency (ms/question) |
|---|---|---|---|---|---|
| dense | 33% | 47% | 47% | 0.389 | 63 |
| hybrid | 47% | 60% | 67% | 0.550 | 53 |
| hybrid_rerank | 60% | 67% | 73% | 0.650 | 2252 |

Rank of the chunk containing the evidence (- = not retrieved).

| Id | Question | dense | hybrid | hybrid_rerank |
|---|---|---|---|---|
| p01 | Quelles sont les deux grandes sortes de principautés selon Machiavel ? | - | 2 | - |
| p02 | Comment Machiavel définit-il les principautés héréditaires ? | 1 | 1 | 1 |
| p03 | Quel exemple Machiavel donne-t-il d'une principauté entièrement nouvelle ? | - | - | - |
| p04 | Quel exemple d'État ajouté à un État héréditaire est cité au chapitre I ? | - | - | - |
| p05 | Comment acquiert-on les principautés ecclésiastiques ? | 1 | 1 | 1 |
| p06 | Pourquoi les principautés ecclésiastiques sont-elles faciles à conserver ? | 1 | 1 | 1 |
| p07 | Que se passe-t-il pour celui qui devient prince par la seule faveur de la fortune ? | - | 1 | 1 |
| p08 | Quels deux exemples Machiavel donne-t-il pour devenir prince par habileté ou par fortune ? | 2 | 2 | 1 |
| p09 | Quand un usurpateur doit-il commettre ses cruautés ? | - | 1 | 1 |
| p10 | Vaut-il mieux être aimé que craint ? | 1 | 1 | 1 |
| p11 | Quels animaux le prince doit-il imiter ? | 1 | 4 | 2 |
| p12 | Que dit Machiavel des troupes mercenaires et auxiliaires ? | - | - | 4 |
| p13 | Quelle part de nos actions la fortune gouverne-t-elle selon Machiavel ? | - | - | 1 |
| p14 | Pourquoi Machiavel dit-il que la fortune est une femme ? | 3 | 1 | 1 |
| p15 | Par quels moyens une principauté peut-elle être acquise selon le chapitre I ? | - | - | - |

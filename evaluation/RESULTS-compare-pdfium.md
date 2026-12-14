# Retrieval comparison (no LLM)

- Date (UTC): 2026-12-14 10:06
- Document: `handbook.pdf`
- 25 answerable questions, k=5, candidate_k=20
- Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

| Mode | hit@1 | hit@3 | hit@5 | MRR | Latency (ms/question) |
|---|---|---|---|---|---|
| dense | 88% | 92% | 92% | 0.900 | 51 |
| hybrid | 88% | 92% | 96% | 0.908 | 39 |
| hybrid_rerank | 100% | 100% | 100% | 1.000 | 1022 |

Rank of the chunk containing the evidence (- = not retrieved).

| Id | Question | dense | hybrid | hybrid_rerank |
|---|---|---|---|---|
| q01 | In which city is Bluefern Robotics headquartered? | 1 | 1 | 1 |
| q02 | Combien d'employés compte l'entreprise ? | - | - | 1 |
| q03 | What are the core working hours? | 1 | 1 | 1 |
| q04 | Combien de jours de télétravail par semaine sont autorisés ? | 1 | 1 | 1 |
| q05 | In which months do Fridays end earlier, and at what time? | 1 | 1 | 1 |
| q06 | How many days of paid annual leave do employees get? | 1 | 1 | 1 |
| q07 | Après combien d'années de service obtient-on des jours de congé supplémentaires ? | 1 | 1 | 1 |
| q08 | After how many consecutive days of sick leave is a medical certificate required? | 1 | 1 | 1 |
| q09 | Quel est le plafond de remboursement d'une nuit d'hôtel en Europe ? | 1 | 1 | 1 |
| q10 | What is the daily meal allowance on business trips? | 1 | 1 | 1 |
| q11 | How long do employees have to submit an expense report? | - | 5 | 1 |
| q12 | Combien de caractères un mot de passe doit-il contenir au minimum ? | 1 | 1 | 1 |
| q13 | Within what time must a phishing email be reported, and to which address? | 1 | 1 | 1 |
| q14 | What is the annual learning budget per employee? | 1 | 1 | 1 |
| q15 | Combien de temps dure le programme de mentorat ? | 1 | 1 | 1 |
| q16 | From what value must gifts be declared? | 1 | 1 | 1 |
| q17 | Quel est le délai de préavis d'un ingénieur après la période d'essai ? | 1 | 1 | 1 |
| q22 | Quelle est l'adresse e-mail de la ligne d'éthique ? | 1 | 1 | 1 |
| q23 | What is the phone number of the ethics line? | 1 | 1 | 1 |
| q24 | Combien de semaines de congé parental le second parent obtient-il ? | 1 | 1 | 1 |
| q25 | How many hours per week are reserved for Friday Labs? | 2 | 2 | 1 |
| q26 | Quel est le plafond d'hôtel par nuit hors d'Europe ? | 1 | 1 | 1 |
| q27 | Within how many days must a conflict of interest be declared? | 1 | 1 | 1 |
| q28 | Sous combien de jours ouvrés faut-il rendre son ordinateur en partant ? | 1 | 1 | 1 |
| q29 | How many days of unused leave can be carried over? | 1 | 1 | 1 |

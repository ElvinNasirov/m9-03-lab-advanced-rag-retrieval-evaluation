# Eval Results — Lab 3: Hybrid Search vs Dense Baseline

## Setup

| Component | Detail |
|-----------|--------|
| Baseline | Dense vector retrieval — cosine similarity, top-3 |
| Upgraded | Hybrid search — 70% dense + 30% BM25, top-3 |
| Embedding model | `gemini-embedding-001` via Gemini API |
| Generation model | `gemini-3.1-flash-lite` |
| LLM judge | `gemini-3.1-flash-lite` — faithfulness verdict: yes / no |
| Eval set size | 5 questions, each paired with an expected passage ID |
| Exact-term question | Q1 — error code `0x80070005` → expected `kb-08` |

## Comparison Table

| Metric | Baseline (Dense) | Upgraded (Hybrid) | Δ |
|--------|-----------------|-------------------|---|
| Hit Rate | 100% (5/5) | 100% (5/5) | 0% |
| Faithfulness | 100% (5/5) | 100% (5/5) | 0% |

## Per-Question Detail

| # | Question | Expected | Base Hit | Hybrid Hit | Base Faith | Hybrid Faith |
|---|----------|----------|----------|------------|------------|--------------|
| 1 | What does error code 0x80070005 mean and how do I fix it? | `kb-08` | ✅ | ✅ | yes | yes |
| 2 | How do I reset my account password? | `kb-07` | ✅ | ✅ | yes | yes |
| 3 | How do I cancel my subscription? | `kb-05` | ✅ | ✅ | yes | yes |
| 4 | What is the refund policy and how many days do I have to ret | `kb-04` | ✅ | ✅ | yes | yes |
| 5 | When is the office kitchen restocked? | `kb-10` | ✅ | ✅ | yes | yes |

## Conclusion

Hit rate was identical for both setups (5/5). Dense embeddings already captured all test queries adequately in this small knowledge base. Faithfulness was equal for both setups (5/5). The eval set included one exact-term question (error code `0x80070005`) designed to stress-test pure dense retrieval. On a 10-passage knowledge base the scores are indicative; a larger KB would give a more definitive signal.

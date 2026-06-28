#!/usr/bin/env python3
"""
Lab 3: Hybrid Search vs Dense Baseline — Retrieval Evaluation
"""

import json
import os
import sys
import time
import numpy as np
from typing import List, Dict

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    sys.exit("Missing: pip install rank-bm25")

try:
    from google import genai
    from google.genai import types
except ImportError:
    sys.exit("Missing: pip install google-genai")

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
if not GOOGLE_API_KEY:
    sys.exit("ERROR: Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable before running.")
client      = genai.Client(api_key=GOOGLE_API_KEY)
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.1-flash-lite"
TOP_K       = 3
ALPHA       = 0.7

# ── Knowledge Base ────────────────────────────────────────────────────────────
def load_kb(path="knowledge_base.json"):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    for key in ("passages", "documents", "items", "data"):
        if key in data:
            return data[key]
    raise ValueError(f"Cannot find passages list in {path}. Keys: {list(data.keys())}")

KB            = load_kb()
passage_texts = [p.get("content", p.get("text", "")) for p in KB]
passage_ids   = [str(p.get("id", p.get("_id", str(i)))) for i, p in enumerate(KB)]

# ── Eval Set ──────────────────────────────────────────────────────────────────
EVAL_SET: List[Dict] = [
    {"question": "What does error code 0x80070005 mean and how do I fix it?",
     "expected_id": "kb-08"},
    {"question": "How do I reset my account password?",
     "expected_id": "kb-07"},
    {"question": "How do I cancel my subscription?",
     "expected_id": "kb-05"},
    {"question": "What is the refund policy and how many days do I have to return an item?",
     "expected_id": "kb-04"},
    {"question": "When is the office kitchen restocked?",
     "expected_id": "kb-10"},
]

# ── Embeddings ────────────────────────────────────────────────────────────────
_cache: Dict[str, np.ndarray] = {}

def embed(text: str, task_type: str = "retrieval_document") -> np.ndarray:
    key = f"{task_type}|{text}"
    if key not in _cache:
        time.sleep(0.12)
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=text,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        _cache[key] = np.array(result.embeddings[0].values)
    return _cache[key]

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

def minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    return np.zeros_like(arr) if hi == lo else (arr - lo) / (hi - lo)

print("Embedding knowledge base (runs once, cached)...")
passage_embs = [embed(t) for t in passage_texts]
print(f"Done — {len(KB)} passages embedded.\n")

# ── BM25 Index ────────────────────────────────────────────────────────────────
bm25 = BM25Okapi([t.lower().split() for t in passage_texts])

# ── Retrieval ─────────────────────────────────────────────────────────────────
def retrieve_dense(query: str, top_k: int = TOP_K) -> List[Dict]:
    q_emb  = embed(query, "retrieval_query")
    scores = [(cosine(q_emb, p), i) for i, p in enumerate(passage_embs)]
    scores.sort(reverse=True)
    return [{**KB[i], "_id_str": passage_ids[i], "_score": s} for s, i in scores[:top_k]]

def retrieve_hybrid(query: str, top_k: int = TOP_K) -> List[Dict]:
    q_emb     = embed(query, "retrieval_query")
    dense_raw = np.array([cosine(q_emb, p) for p in passage_embs])
    bm25_raw  = np.array(bm25.get_scores(query.lower().split()))
    combined  = ALPHA * minmax(dense_raw) + (1.0 - ALPHA) * minmax(bm25_raw)
    ranked    = sorted(enumerate(combined), key=lambda x: x[1], reverse=True)
    return [{**KB[i], "_id_str": passage_ids[i], "_score": float(s)} for i, s in ranked[:top_k]]

# ── Generation ────────────────────────────────────────────────────────────────
_last_generation_call = 0.0
MIN_GENERATION_INTERVAL = 7.0


def call_model(
    prompt: str,
    max_output_tokens: int = 256,
    retries: int = 3,
) -> str:
    global _last_generation_call

    for attempt in range(retries):
        elapsed = time.monotonic() - _last_generation_call

        if elapsed < MIN_GENERATION_INTERVAL:
            time.sleep(MIN_GENERATION_INTERVAL - elapsed)

        try:
            response = client.models.generate_content(
                model=GEN_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=max_output_tokens,
                ),
            )

            _last_generation_call = time.monotonic()

            text = (response.text or "").strip()
            if not text:
                raise RuntimeError("Gemini returned an empty response.")

            return text

        except Exception as exc:
            message = str(exc)

            if "limit: 0" in message:
                raise RuntimeError(
                    f"No active quota for model {GEN_MODEL}. "
                    "Waiting and retrying will not fix this."
                ) from exc

            if "PerDay" in message or "requests per day" in message.lower():
                raise RuntimeError(
                    f"Daily quota exhausted for model {GEN_MODEL}. "
                    "The run cannot continue until the quota resets "
                    "or another permitted provider is used."
                ) from exc

            if attempt == retries - 1:
                raise

            wait_seconds = 20 * (attempt + 1)
            print(
                f"  API error: {exc.__class__.__name__}. "
                f"Retrying after {wait_seconds}s..."
            )
            time.sleep(wait_seconds)

    raise RuntimeError("Model call failed unexpectedly.")

def generate_answer(question: str, docs: List[Dict]) -> str:
    context = "\n\n".join(
        f"[{d['_id_str']}] {d.get('content', d.get('text', ''))}" for d in docs
    )
    prompt = (
        "Answer the question using ONLY the context below. Be concise.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    return call_model(prompt, max_output_tokens=256)

# ── LLM-as-Judge ─────────────────────────────────────────────────────────────
def judge_faithfulness(question: str, answer: str, docs: List[Dict]) -> str:
    context = "\n\n".join(d.get("content", d.get("text", "")) for d in docs)
    prompt = (
        "You are a strict faithfulness judge.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer: {answer}\n\n"
        "Is every claim in the answer fully supported by the context above? "
        "Reply with exactly one word: yes or no."
    )
    resp = call_model(prompt, max_output_tokens=8)
    return "yes" if "yes" in resp.lower() else "no"

# ── Evaluation Loop ───────────────────────────────────────────────────────────
def evaluate(retrieve_fn, label: str) -> List[Dict]:
    print(f"\n{'='*58}")
    print(f"  {label}")
    print(f"{'='*58}")
    rows = []
    for item in EVAL_SET:
        q, exp_id = item["question"], str(item["expected_id"])
        docs     = retrieve_fn(q)
        ret_ids  = [d["_id_str"] for d in docs]
        hit      = 1 if exp_id in ret_ids else 0
        answer   = generate_answer(q, docs)
        faithful = judge_faithfulness(q, answer, docs)

        print(f"\nQ:        {q}")
        print(f"Expected: {exp_id}  |  Retrieved: {ret_ids}")
        print(f"Hit: {'✅' if hit else '❌'}  |  Faithful: {faithful}")
        print(f"Answer:   {answer[:130]}...")
        rows.append({"question": q, "expected_id": exp_id,
                     "retrieved_ids": ret_ids, "hit": hit,
                     "answer": answer, "faithful": faithful})
    return rows

baseline_rows = evaluate(retrieve_dense,  "Baseline — Dense Only")
hybrid_rows   = evaluate(retrieve_hybrid, "Upgraded — Hybrid (Dense + BM25)")

# ── Aggregate Metrics ─────────────────────────────────────────────────────────
def metrics(rows):
    n = len(rows)
    return {
        "hit_rate":     sum(r["hit"] for r in rows) / n,
        "faithfulness": sum(1 for r in rows if r["faithful"] == "yes") / n,
        "n": n,
    }

bm = metrics(baseline_rows)
hm = metrics(hybrid_rows)
n  = bm["n"]

print(f"\n{'Metric':<26} {'Baseline':>12} {'Hybrid':>12}")
print("-" * 52)
print(f"{'Hit Rate':<26} {bm['hit_rate']:>11.0%} {hm['hit_rate']:>11.0%}")
print(f"{'Faithfulness':<26} {bm['faithfulness']:>11.0%} {hm['faithfulness']:>11.0%}")

# ── Write eval_results.md ─────────────────────────────────────────────────────
hit_b   = sum(r["hit"] for r in baseline_rows)
hit_h   = sum(r["hit"] for r in hybrid_rows)
faith_b = sum(1 for r in baseline_rows if r["faithful"] == "yes")
faith_h = sum(1 for r in hybrid_rows  if r["faithful"] == "yes")

hit_delta   = hm["hit_rate"]     - bm["hit_rate"]
faith_delta = hm["faithfulness"] - bm["faithfulness"]

def sign(v):
    return f"+{v:.0%}" if v > 0 else f"{v:.0%}"

detail_rows = ""
for i, (br, hr) in enumerate(zip(baseline_rows, hybrid_rows), 1):
    q = br["question"][:60].replace("|", "\\|")
    detail_rows += (
        f"| {i} | {q} | `{br['expected_id']}` "
        f"| {'✅' if br['hit'] else '❌'} | {'✅' if hr['hit'] else '❌'} "
        f"| {br['faithful']} | {hr['faithful']} |\n"
    )

if hit_delta > 0:
    hit_line = (
        f"Hybrid search improved hit rate by {sign(hit_delta)} ({hit_b}/{n} → {hit_h}/{n}), "
        f"confirming that BM25 captures exact keyword signals that dense vectors miss."
    )
elif hit_delta < 0:
    hit_line = (
        f"Hybrid search reduced hit rate by {sign(hit_delta)} ({hit_b}/{n} → {hit_h}/{n}). "
        f"BM25 introduced noise, pushing relevant passages out of the top-{TOP_K}."
    )
else:
    hit_line = (
        f"Hit rate was identical for both setups ({hit_b}/{n}). "
        f"Dense embeddings already captured all test queries adequately in this small knowledge base."
    )

if faith_delta > 0:
    faith_line = f"Faithfulness improved by {sign(faith_delta)} ({faith_b}/{n} → {faith_h}/{n})."
elif faith_delta < 0:
    faith_line = f"Faithfulness fell by {sign(faith_delta)} ({faith_b}/{n} → {faith_h}/{n}), likely because a wrong passage entered the context."
else:
    faith_line = f"Faithfulness was equal for both setups ({faith_b}/{n})."

md = f"""# Eval Results — Lab 3: Hybrid Search vs Dense Baseline

## Setup

| Component | Detail |
|-----------|--------|
| Baseline | Dense vector retrieval — cosine similarity, top-{TOP_K} |
| Upgraded | Hybrid search — {int(ALPHA*100)}% dense + {int((1-ALPHA)*100)}% BM25, top-{TOP_K} |
| Embedding model | `{EMBED_MODEL}` via Gemini API |
| Generation model | `{GEN_MODEL}` |
| LLM judge | `{GEN_MODEL}` — faithfulness verdict: yes / no |
| Eval set size | {n} questions, each paired with an expected passage ID |
| Exact-term question | Q1 — error code `0x80070005` → expected `kb-08` |

## Comparison Table

| Metric | Baseline (Dense) | Upgraded (Hybrid) | Δ |
|--------|-----------------|-------------------|---|
| Hit Rate | {bm['hit_rate']:.0%} ({hit_b}/{n}) | {hm['hit_rate']:.0%} ({hit_h}/{n}) | {sign(hit_delta)} |
| Faithfulness | {bm['faithfulness']:.0%} ({faith_b}/{n}) | {hm['faithfulness']:.0%} ({faith_h}/{n}) | {sign(faith_delta)} |

## Per-Question Detail

| # | Question | Expected | Base Hit | Hybrid Hit | Base Faith | Hybrid Faith |
|---|----------|----------|----------|------------|------------|--------------|
{detail_rows}
## Conclusion

{hit_line} {faith_line} The eval set included one exact-term question (error code `0x80070005`) designed to stress-test pure dense retrieval. On a 10-passage knowledge base the scores are indicative; a larger KB would give a more definitive signal.
"""

with open("eval_results.md", "w", encoding="utf-8") as f:
    f.write(md)

print("\n✅ eval_results.md written.")
print("✅ Done. Ready to commit.")
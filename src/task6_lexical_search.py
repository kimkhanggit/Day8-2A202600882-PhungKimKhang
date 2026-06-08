"""
Task 6 — Lexical Search Module (BM25).

BM25 is implemented directly to keep the repository runnable even when
`rank-bm25` is not installed.
"""

import math
from collections import Counter

from .local_rag import load_or_build_chunks, tokenize

CORPUS: list[dict] = []


def build_bm25_index(corpus: list[dict]):
    """Xây dựng BM25 index từ corpus."""
    tokenized = [tokenize(doc["content"]) for doc in corpus]
    doc_freq = Counter(term for doc in tokenized for term in set(doc))
    avgdl = sum(len(doc) for doc in tokenized) / max(len(tokenized), 1)
    return {"tokenized": tokenized, "doc_freq": doc_freq, "avgdl": avgdl, "n": len(tokenized)}


def _bm25_score(query_tokens: list[str], doc_tokens: list[str], index: dict) -> float:
    counts = Counter(doc_tokens)
    score = 0.0
    k1 = 1.5
    b = 0.75
    doc_len = len(doc_tokens) or 1
    for term in query_tokens:
        tf = counts.get(term, 0)
        if tf == 0:
            continue
        df = index["doc_freq"].get(term, 0)
        idf = math.log((index["n"] - df + 0.5) / (df + 0.5) + 1.0)
        denom = tf + k1 * (1 - b + b * doc_len / max(index["avgdl"], 1))
        score += idf * (tf * (k1 + 1)) / denom
    return score


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """Tìm kiếm từ khóa sử dụng BM25."""
    global CORPUS
    CORPUS = load_or_build_chunks()
    if not CORPUS:
        return []

    index = build_bm25_index(CORPUS)
    query_tokens = tokenize(query)
    scored = []
    for idx, doc_tokens in enumerate(index["tokenized"]):
        score = _bm25_score(query_tokens, doc_tokens, index)
        if score > 0:
            scored.append(
                {
                    "content": CORPUS[idx]["content"],
                    "score": float(score),
                    "metadata": CORPUS[idx].get("metadata", {}),
                }
            )
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]


if __name__ == "__main__":
    results = lexical_search("Điều 249 tàng trữ trái phép chất ma túy", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")

"""
Task 7 — Reranking Module.

Implements RRF, MMR and a local cross-encoder-style fallback. The local fallback
rescales candidates using the original retrieval score plus query-term overlap.
"""

from .local_rag import cosine_sparse, term_vector, tokenize


def rerank_cross_encoder(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Rerank candidates without requiring an external reranker API."""
    query_terms = set(tokenize(query))
    results = []
    for item in candidates:
        content_terms = set(tokenize(item.get("content", "")))
        overlap = len(query_terms & content_terms) / max(len(query_terms), 1)
        score = 0.65 * float(item.get("score", 0.0)) + 0.35 * overlap
        updated = item.copy()
        updated["score"] = float(score)
        updated.setdefault("metadata", {})
        results.append(updated)
    return sorted(results, key=lambda item: item["score"], reverse=True)[:top_k]


def rerank_mmr(
    query_embedding,
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:
    """Maximal Marginal Relevance: balance relevance and diversity."""
    selected: list[int] = []
    remaining = list(range(len(candidates)))
    vectors = [
        candidate.get("embedding") or term_vector(tokenize(candidate.get("content", "")))
        for candidate in candidates
    ]
    query_vec = query_embedding if isinstance(query_embedding, dict) else {}

    for _ in range(min(top_k, len(candidates))):
        best_idx = None
        best_score = float("-inf")
        for idx in remaining:
            relevance = float(candidates[idx].get("score", 0.0))
            if query_vec:
                relevance = cosine_sparse(query_vec, vectors[idx])
            diversity_penalty = 0.0
            for sel_idx in selected:
                diversity_penalty = max(diversity_penalty, cosine_sparse(vectors[idx], vectors[sel_idx]))
            mmr_score = lambda_param * relevance - (1 - lambda_param) * diversity_penalty
            if mmr_score > best_score:
                best_idx = idx
                best_score = mmr_score
        if best_idx is None:
            break
        item = candidates[best_idx].copy()
        item["score"] = float(best_score)
        candidates[best_idx] = item
        selected.append(best_idx)
        remaining.remove(best_idx)
    return [candidates[i] for i in selected]


def rerank_rrf(ranked_lists: list[list[dict]], top_k: int = 5, k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion over multiple ranked lists."""
    rrf_scores: dict[str, float] = {}
    content_map: dict[str, dict] = {}
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, 1):
            key = item.get("content", "")
            if not key:
                continue
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1 / (k + rank)
            content_map[key] = item

    results = []
    for content, score in sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]:
        item = content_map[content].copy()
        item["score"] = float(score)
        item.setdefault("metadata", {})
        results.append(item)
    return results


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "cross_encoder",
) -> list[dict]:
    """Unified reranking interface."""
    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    if method == "mmr":
        return rerank_mmr(term_vector(tokenize(query)), candidates, top_k)
    if method == "rrf":
        return rerank_rrf([candidates], top_k=top_k)
    raise ValueError(f"Unknown rerank method: {method}")


if __name__ == "__main__":
    dummy_candidates = [
        {"content": "Điều 249: Tội tàng trữ trái phép chất ma túy", "score": 0.8, "metadata": {}},
        {"content": "Nghệ sĩ bị bắt vì sử dụng ma túy", "score": 0.7, "metadata": {}},
        {"content": "Python programming", "score": 0.4, "metadata": {}},
    ]
    for r in rerank("hình phạt tàng trữ ma túy", dummy_candidates, top_k=2):
        print(f"[{r['score']:.3f}] {r['content']}")

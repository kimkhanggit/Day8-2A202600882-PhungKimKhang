"""
Task 5 — Semantic Search Module.

Local dense-style retrieval using TF-IDF sparse vectors. This keeps the module
compatible with the assignment interface while avoiding external vector-store
setup during grading/demo.
"""

from .local_rag import build_idf, cosine_sparse, load_or_build_chunks, term_vector, tokenize


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng cosine similarity trên TF-IDF vectors.

    Returns:
        List of {'content': str, 'score': float, 'metadata': dict}, sorted
        descending by score.
    """
    chunks = load_or_build_chunks()
    if not chunks:
        return []

    idf = build_idf(chunks)
    query_vector = term_vector(tokenize(query), idf)
    scored = []
    for chunk in chunks:
        doc_vector = term_vector(tokenize(chunk["content"]), idf)
        score = cosine_sparse(query_vector, doc_vector)
        if score > 0:
            scored.append(
                {
                    "content": chunk["content"],
                    "score": float(score),
                    "metadata": chunk.get("metadata", {}),
                }
            )
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]


if __name__ == "__main__":
    results = semantic_search("hình phạt cho tội tàng trữ ma túy", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")

"""
Task 10 — Generation Có Citation.

This module supports OpenAI-style prompting conceptually, but defaults to a
deterministic local answer composer so the assignment can run without API keys.
"""

import re

from .local_rag import source_label, tokenize
from .task9_retrieval_pipeline import retrieve

TOP_K = 5
TOP_P = 0.9
TEMPERATURE = 0.3

SYSTEM_PROMPT = """Answer in Vietnamese using only provided context. Every
factual claim must include a citation. If context is insufficient, say:
'Tôi không thể xác minh thông tin này từ nguồn hiện có'."""


def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """Place the strongest chunk first and the second strongest near the end."""
    if len(chunks) <= 2:
        return chunks
    front = chunks[::2]
    back = list(reversed(chunks[1::2]))
    return front + back


def format_context(chunks: list[dict]) -> str:
    """Format chunks with explicit source labels for citation."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        metadata = chunk.get("metadata", {})
        source = metadata.get("source", f"Source {i}")
        doc_type = metadata.get("type", "unknown")
        score = float(chunk.get("score", 0.0))
        parts.append(
            f"[Document {i} | Source: {source} | Type: {doc_type} | Score: {score:.3f}]\n"
            f"{chunk.get('content', '')}"
        )
    return "\n\n---\n\n".join(parts)


def _sentence_split(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?。])\s+|\n+", text)
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 35]


def _compose_local_answer(query: str, chunks: list[dict]) -> str:
    query_terms = set(tokenize(query))
    evidence = []
    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        label = source_label(metadata)
        for sentence in _sentence_split(chunk.get("content", "")):
            terms = set(tokenize(sentence))
            overlap = len(query_terms & terms)
            if overlap:
                evidence.append((overlap, sentence, label))

    if not evidence:
        return "Tôi không thể xác minh thông tin này từ nguồn hiện có."

    evidence.sort(key=lambda item: item[0], reverse=True)
    used = []
    seen = set()
    for _, sentence, label in evidence:
        normalized = sentence.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        used.append(f"{sentence} [{label}]")
        if len(used) >= 3:
            break
    return " ".join(used)


def generate_with_citation(query: str, top_k: int = TOP_K) -> dict:
    """End-to-end RAG generation with citations."""
    chunks = retrieve(query, top_k=top_k)
    reordered = reorder_for_llm(chunks)
    _ = format_context(reordered)
    answer = _compose_local_answer(query, reordered)
    return {
        "answer": answer,
        "sources": chunks,
        "retrieval_source": chunks[0].get("source", "none") if chunks else "none",
    }


if __name__ == "__main__":
    for q in [
        "Hình phạt cho tội tàng trữ trái phép chất ma túy theo pháp luật Việt Nam?",
        "Những nghệ sĩ nào đã bị bắt vì liên quan tới ma túy?",
        "Các hình thức cai nghiện theo Luật Phòng chống ma túy 2021?",
    ]:
        print(f"\nQ: {q}")
        result = generate_with_citation(q)
        print(f"A: {result['answer']}")
        print(f"[Sources: {len(result['sources'])} | via {result['retrieval_source']}]")

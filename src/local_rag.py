"""Local utilities for the Day 8 RAG pipeline.

The assignment mentions external systems such as Weaviate, PageIndex and LLM
APIs. This module keeps a deterministic local fallback so the repository can be
tested and demoed without service credentials.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
STANDARDIZED_DIR = DATA_DIR / "standardized"
INDEX_PATH = DATA_DIR / "index" / "chunks.json"

TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenize Vietnamese text with a lightweight regex tokenizer."""
    return [token.lower() for token in TOKEN_RE.findall(text)]


def load_markdown_documents() -> list[dict]:
    documents = []
    for md_file in sorted(STANDARDIZED_DIR.rglob("*.md")):
        if md_file.name.startswith("."):
            continue
        content = md_file.read_text(encoding="utf-8").strip()
        if not content:
            continue
        rel = md_file.relative_to(STANDARDIZED_DIR)
        doc_type = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        documents.append(
            {
                "content": content,
                "metadata": {
                    "source": md_file.name,
                    "path": str(rel),
                    "type": doc_type,
                },
            }
        )
    return documents


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        while len(paragraph) > chunk_size:
            chunks.append(paragraph[:chunk_size].strip())
            start = max(chunk_size - chunk_overlap, 1)
            paragraph = paragraph[start:].strip()
        current = paragraph

    if current:
        chunks.append(current)
    return [chunk for chunk in chunks if chunk]


def chunk_documents_local(
    documents: list[dict], chunk_size: int = 500, chunk_overlap: int = 50
) -> list[dict]:
    chunks = []
    for doc in documents:
        for index, text in enumerate(split_text(doc["content"], chunk_size, chunk_overlap)):
            chunks.append(
                {
                    "content": text,
                    "metadata": {**doc["metadata"], "chunk_index": index},
                }
            )
    return chunks


def load_or_build_chunks(chunk_size: int = 500, chunk_overlap: int = 50) -> list[dict]:
    if INDEX_PATH.exists():
        try:
            return json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return chunk_documents_local(load_markdown_documents(), chunk_size, chunk_overlap)


def save_chunks(chunks: list[dict]) -> None:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")


def term_vector(tokens: list[str], idf: dict[str, float] | None = None) -> dict[str, float]:
    counts = Counter(tokens)
    if not counts:
        return {}
    length = math.sqrt(sum(value * value for value in counts.values())) or 1.0
    vector = {}
    for term, count in counts.items():
        weight = count / length
        if idf:
            weight *= idf.get(term, 1.0)
        vector[term] = weight
    return vector


def cosine_sparse(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(value * right.get(term, 0.0) for term, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values())) or 1.0
    right_norm = math.sqrt(sum(value * value for value in right.values())) or 1.0
    return dot / (left_norm * right_norm)


def build_idf(chunks: list[dict]) -> dict[str, float]:
    docs = [set(tokenize(chunk["content"])) for chunk in chunks]
    n_docs = max(len(docs), 1)
    df = Counter(term for doc_terms in docs for term in doc_terms)
    return {
        term: math.log((n_docs + 1) / (freq + 0.5)) + 1.0
        for term, freq in df.items()
    }


def source_label(metadata: dict, fallback: str = "Nguồn") -> str:
    source = metadata.get("source") or fallback
    return Path(str(source)).stem.replace("-", " ").title()

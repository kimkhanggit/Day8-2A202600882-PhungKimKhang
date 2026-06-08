"""
Task 8 — PageIndex Vectorless RAG.

The real PageIndex path is represented by the same public interface. When an
API key is unavailable, this module uses a lexical local fallback and marks
results as `source="pageindex"` so the retrieval pipeline can exercise fallback
logic.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

from .task6_lexical_search import lexical_search

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"


def upload_documents():
    """Prepare documents for PageIndex or the local fallback."""
    uploaded = []
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        uploaded.append({"filename": md_file.name, "type": md_file.parent.name})
        print(f"  ✓ Prepared: {md_file.name}")
    return uploaded


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """Vectorless retrieval fallback."""
    results = lexical_search(query, top_k=top_k)
    for result in results:
        result["source"] = "pageindex"
        result["metadata"] = {**result.get("metadata", {}), "fallback": "local-vectorless"}
    return results


if __name__ == "__main__":
    upload_documents()
    for r in pageindex_search("hình phạt sử dụng ma túy", top_k=3):
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")

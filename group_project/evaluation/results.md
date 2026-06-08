# RAG Evaluation Results

## Framework sử dụng

Local heuristic evaluator inspired by RAGAS. Metrics are computed from token overlap between answer, expected answer, and retrieved contexts.

## Overall Scores

| Metric | Config A (hybrid + rerank) | Config B (hybrid no rerank) | Δ |
|--------|---------------------------|-----------------------------|---|
| Faithfulness | 91.7% | 98.3% | -6.6% |
| Answer Relevance | 72.2% | 67.7% | 4.5% |
| Context Recall | 95.7% | 98.2% | -2.6% |
| Context Precision | 100.0% | 100.0% | 0.0% |
| **Average** | 89.9% | 91.0% | -1.2% |

## A/B Comparison Analysis

**Config A:** hybrid retrieval combines semantic TF-IDF and BM25 with RRF, then applies local reranking before generation with citations.

**Config B:** hybrid retrieval combines semantic TF-IDF and BM25 with RRF but skips reranking.

**Kết luận:** Config B scores slightly higher overall in this local heuristic evaluation. Config A still has better answer relevance, while Config B benefits from copying more context and therefore scores higher on faithfulness/recall.

## Worst Performers (Bottom 3)

| # | Question | Faithfulness | Relevance | Recall | Failure Stage | Root Cause |
|---|----------|-------------|-----------|--------|---------------|------------|
| 1 | Nghị định 105/2021/NĐ-CP hướng dẫn nội dung nào? | 84.4% | 25.8% | 100.0% | generation | Rule-based composer may omit some expected wording |
| 2 | Vụ diễn viên C phân biệt hành vi sử dụng và tổ chức sử dụng như thế nào? | 93.6% | 34.5% | 100.0% | generation | Rule-based composer may omit some expected wording |
| 3 | Điều 251 Bộ luật Hình sự xử lý hành vi gì? | 90.0% | 54.5% | 72.7% | generation | Rule-based composer may omit some expected wording |

## Recommendations

### Cải tiến 1
**Action:** Replace local TF-IDF embeddings with BAAI/bge-m3 or OpenAI text-embedding-3-small.  
**Expected impact:** Better Vietnamese semantic recall for paraphrased legal questions.

### Cải tiến 2
**Action:** Use a real cross-encoder reranker such as Jina multilingual reranker.  
**Expected impact:** Better ordering of contexts before generation.

### Cải tiến 3
**Action:** Use an LLM judge through RAGAS/DeepEval when API credentials are available.  
**Expected impact:** More reliable faithfulness and answer relevance scoring than lexical overlap.

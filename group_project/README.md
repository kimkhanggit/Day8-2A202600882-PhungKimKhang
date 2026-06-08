# Bài Tập Nhóm — RAG Evaluation Pipeline

## Mục Tiêu

Xây dựng pipeline đánh giá chất lượng RAG cho chủ đề pháp luật Việt Nam về ma túy và các bài báo liên quan đến nghệ sĩ. Nhóm chỉ có một thành viên nên phần tích hợp dùng trực tiếp pipeline cá nhân trong `src/`.

## Sản Phẩm Đã Chọn

Chọn **Yêu cầu 2: RAG Evaluation Pipeline**.

Deliverables:

- `evaluation/golden_dataset.json`: 15 cặp Q&A.
- `evaluation/eval_pipeline.py`: script chạy evaluation và A/B comparison.
- `evaluation/results.md`: báo cáo điểm, worst performers và đề xuất cải tiến.

## Kiến Trúc Hệ Thống

```text
Markdown Corpus
  -> Task 4 Chunking + Local JSON Index
  -> Task 5 Semantic TF-IDF Search
  -> Task 6 BM25 Lexical Search
  -> Task 9 RRF Hybrid Retrieval
  -> Task 7 Local Reranking
  -> Task 10 Citation Generation
  -> Group Evaluation Metrics
```

## Phân Công Công Việc

| Thành viên | MSSV | Nhiệm vụ | Trạng thái |
|-----------|------|----------|------------|
| Khang | N/A | Thu thập dữ liệu, implement RAG pipeline, tạo golden dataset, chạy A/B evaluation, viết báo cáo | Hoàn thành |

## Hướng Dẫn Chạy

```bash
# Từ thư mục repo
python3 -m src.task4_chunking_indexing
python3 -m pytest tests/test_individual.py -v
python3 group_project/evaluation/eval_pipeline.py
```

Kết quả evaluation được ghi vào `group_project/evaluation/results.md`.

## Ghi Chú Kỹ Thuật

Pipeline ưu tiên chạy local để demo không phụ thuộc API key. PageIndex và LLM generation được thay bằng fallback local có cùng interface, giúp vẫn kiểm tra được retrieval, fallback logic, citation formatting và evaluation.

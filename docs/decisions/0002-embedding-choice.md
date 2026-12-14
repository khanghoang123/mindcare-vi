# 0002. Chọn model embedding

- **Trạng thái:** Chấp nhận (14/12/2026)
- **Cấu hình:** `configs/retrieval/e2b_vi_embedding_v2.yaml`

## Bối cảnh
Baseline dùng `BAAI/bge-m3`, model đa ngữ. Nhóm câu kể triệu chứng bằng lời đời thường (`lay_symptom`) là điểm yếu nhất và chunking theo cấu trúc (ADR 0001) không cải thiện được nhóm này. Ràng buộc: model miễn phí, chạy trên CPU với 16 GB RAM, dùng thẳng trong pipeline `HuggingFaceEmbedding` hiện có.

## Phương án đã cân nhắc
1. **`BAAI/bge-m3`** — đang dùng; repo có sẵn trọng số sparse (`sparse_linear.pt`) cho hybrid search.
2. **`AITeamVN/Vietnamese_Embedding`** — fine-tune từ `bge-m3` trên khoảng 300 nghìn bộ ba tiếng Việt; cùng kiến trúc, 1024 chiều, 2.3 GB.
3. **`AITeamVN/Vietnamese_Embedding_v2`** — cùng tác giả và kiến trúc, khoảng 1.1 triệu bộ ba; thử sau khi phương án 2 không vượt `bge-m3`.
4. Không đo: `Qwen3-Embedding-0.6B` (khác họ model, cần câu hướng dẫn cho truy vấn), bi-encoder dựa trên PhoBERT (bắt buộc tách từ, tối đa 256 token, ngắn hơn chunk 512 token), các model 4B–8B (vượt khả năng CPU 16 GB RAM).

## Kết quả đo (dev, 61 câu trong phạm vi, cùng 368 chunk theo cấu trúc)

| Chỉ số | `bge-m3` | `Vietnamese_Embedding` | `Vietnamese_Embedding_v2` |
|---|---:|---:|---:|
| Hit@5 | 82.0% | 78.7% | 85.2% |
| MRR@10 | 0.7107 | 0.6592 | 0.7706 |
| ΔMRR@10 so với `bge-m3` (CI 95%) | — | -0.0515 [-0.1241, +0.0166] | +0.0599 [+0.0072, +0.1209] |
| `lay_symptom` Hit@5 | 61.5% | 53.8% | 69.2% |

- Tiêu chí chốt trước khi chạy: giữ model mới khi CI theo cặp của ΔHit@5 hoặc ΔMRR@10 nằm hẳn trên 0 và chỉ số còn lại không giảm; nếu không phân định được thì giữ `bge-m3`.
- Đã so 2 model trên cùng tập dev; hiệu chỉnh cho 2 lần so sánh (CI 97.5%) thì ΔMRR@10 của v2 là `+0.060` [-0.003, +0.129].

## Quyết định
Dùng `AITeamVN/Vietnamese_Embedding_v2` làm embedding cho các thử nghiệm tiếp theo. Bằng chứng ở mức vừa đủ, nên lựa chọn này phải được xác nhận lại trên tập test cùng cấu hình truy xuất cuối.

## Hệ quả
- v2 không có trọng số sparse như `bge-m3`, nên hybrid search ghép dense v2 với BM25.
- Thang điểm cosine khác `bge-m3` (trung vị top-1 trong phạm vi `0.548` so với `0.674`), nên `similarity_cutoff` phải chọn lại; v2 tách câu ngoài phạm vi rõ hơn (chênh trung vị trong phạm vi − `near_domain` là `0.268` so với `0.112`).
- Một vài chunk (`Ỉa đùn`, `Đái dầm`) lọt top-3 ở nhiều câu lời kể không liên quan → cần reranker.
- Collection `dsm5_e1_structural__vi_emb_v2`; tài nguyên như `bge-m3` (2.3 GB trọng số, dựng 368 chunk mất khoảng 225 s trên CPU).

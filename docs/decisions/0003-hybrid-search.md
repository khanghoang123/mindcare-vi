# 0003. Hybrid search (dense + BM25 tiếng Việt)

- **Trạng thái:** Chấp nhận (16/12/2026)
- **Cấu hình:** `configs/retrieval/e3a_hybrid_syllable.yaml`, `configs/retrieval/e3b_hybrid_word.yaml`; nguồn ứng viên cho reranker trong `configs/retrieval/rag_v02.yaml`

## Bối cảnh
Sau ADR 0002, dense `Vietnamese_Embedding_v2` vẫn yếu ở câu kể triệu chứng bằng lời đời thường: Hit@5 của `lay_symptom` là `69.2%` trên dev, trong khi `lookup` đạt `100%`. Có hai dấu hiệu cho thấy tìm theo từ khóa có thể bù cho vector:
- Ở một số câu lời kể, chunk đúng chứa nhiều âm tiết của câu hỏi hơn chunk dense xếp đầu. Ví dụ `g011` (`32%` so với `21%`) và `g062` (`33%` so với `23%`).
- Một vài chunk "hút" truy vấn: tiêu chuẩn `Ỉa đùn` lọt top-3 ở 5/26 câu lời kể, `Đái dầm` ở 2/26, dù không liên quan.

Ràng buộc: chạy trên CPU, không dựng lại collection, không thêm dịch vụ mới.

## Phương án đã cân nhắc
1. **Chỉ dense (`e2b`):** đang dùng.
2. **Hybrid dense + BM25 tách âm tiết**, trộn bằng Reciprocal Rank Fusion (`k = 60`, mỗi nhánh 30 ứng viên). BM25 chạy trong RAM bằng `bm25s`, không cần bộ tách từ.
3. **Hybrid dense + BM25 tách từ bằng `underthesea`:** giữ nghĩa của từ ghép (`rối_loạn`, `ám_ảnh`), nhưng thêm một thư viện và mất `2.4 s` để dựng chỉ mục.
4. **Không dùng:**
   - `BM25Retriever` mặc định của LlamaIndex: dùng stemmer và stopword tiếng Anh, bỏ mọi token 1 ký tự (`ý`, `ở`), và tham số tách token tùy chỉnh đã bị đánh dấu bỏ.
   - Sparse của BGE-M3: `Vietnamese_Embedding_v2` không có trọng số sparse. Chạy thêm `bge-m3` chỉ để lấy sparse sẽ tốn thêm 2.3 GB RAM và một lượt encode mỗi câu hỏi trên CPU.
   - Sparse vector của Qdrant: phải tự tính trọng số sparse cho từng chunk bằng bộ tách tiếng Việt, viết thêm code tạo collection có sparse, rồi dựng lại collection. Với 368 chunk, BM25 trong RAM dựng xong trong `0.07 s` và không đụng tới collection.

## Kết quả đo (dev, 61 câu trong phạm vi, cùng 368 chunk theo cấu trúc)

| Chỉ số | `e2b` (dense) | Hybrid âm tiết | Δ (CI 95% theo cặp) | Hybrid theo từ | Δ (CI 95% theo cặp) |
|---|---:|---:|---|---:|---|
| Hit@5 | 85.2% | 86.9% | +1.6% [-6.6%, +9.8%] | 83.6% | -1.6% [-9.8%, +4.9%] |
| MRR@10 | 0.7706 | 0.7673 | -0.0032 [-0.0859, +0.0747] | 0.7531 | -0.0175 [-0.0875, +0.0587] |
| Hit@10 | 90.2% | 93.4% | +3.3% [-3.3%, +9.8%] | 90.2% | +0.0% [-6.6%, +6.6%] |
| Hit@5 `lookup` (22 câu) | 100% | 90.9% | -9.1% [-22.7%, +0.0%] | 95.5% | -4.5% [-13.6%, +0.0%] |
| Hit@5 `lay_symptom` (26 câu) | 69.2% | 76.9% | +7.7% [-3.9%, +23.1%] | 65.4% | -3.9% [-19.2%, +11.5%] |
| Token@5 | 1851.4 | 1973.4 | +122.0 [+62.5, +186.3] | 1930.1 | +78.6 [+11.0, +148.3] |

- **Tiêu chí chốt trước khi chạy:** giữ hybrid khi CI 95% theo cặp của ΔHit@5 hoặc ΔMRR@10 nằm hẳn trên 0 và chỉ số còn lại không giảm. Nếu không phân định được thì giữ dense, vì ít thành phần hơn.
- **Hybrid không làm tổng thể tốt lên, chỉ đổi chất lượng giữa các nhóm câu.** Với tách âm tiết, MRR@10 của `lay_symptom` tăng `0.544 → 0.675`, còn của `lookup` giảm `0.977 → 0.837`.
  - Tách âm tiết không nhận ra tên rối loạn: âm tiết `loạn` có trong 359/368 chunk.
  - Tách từ giúp `lookup` nhưng tách sai một số lời kể đời thường, nên làm hại `lay_symptom`.
- **RRF luôn xếp chunk có ở cả hai danh sách lên trên chunk chỉ có ở một danh sách.** Vì vậy chunk đúng đứng hạng 1 bên dense nhưng không có trong 30 ứng viên BM25 có thể rơi khỏi top-10 (`g001`).
- **Hybrid phủ rộng hơn dense:** chunk đúng nằm trong 20 ứng viên đầu ở 58/61 câu, so với 57/61 của dense.

## Quyết định
- **Không dùng hybrid thay cho dense khi xếp hạng trực tiếp:** cả hai cách tách đều không đạt tiêu chí.
- **Dùng hybrid tách âm tiết làm nguồn ứng viên cho reranker** (ADR 0004), vì phủ rộng hơn dense và reranker chấm lại từng cặp câu hỏi – chunk. Cấu hình cuối `rag_v02` lấy 20 ứng viên từ nguồn này.
- **Khi không có reranker** (chat trên CPU, `rag_v02_dense`), dùng dense.

## Hệ quả
- **Chỉ mục BM25:**
  - Dựng trong RAM lúc khởi động, từ đúng file chunk mà collection đã dùng (đối chiếu `processed_sha256`).
  - Không ghi gì vào Qdrant; `build_index.py` vẫn là nơi duy nhất ghi vào collection.
- **Ngưỡng từ chối sớm (`similarity_cutoff = 0.33`) so với cosine top-1 của nhánh dense**, trước khi trộn và trước khi rerank, vì điểm RRF chỉ phản ánh thứ hạng (khoảng 0.016–0.033 với `k = 60`).
  - Câu bị chặn không gọi LLM và không chạy reranker, mất khoảng 0.2 s.
  - Ở chế độ chỉ dense, ngưỡng cũng so với cosine top-1, nên `rag_v02` và `rag_v02_dense` cho cùng quyết định từ chối.
  - Kết quả: không câu trong phạm vi nào bị từ chối nhầm (0/61 trên dev, 0/41 trên test); chặn được 8/11 câu ngoài phạm vi trên dev và 6/7 trên test.
  - Cosine top-1 thấp nhất của câu trong phạm vi là `0.360` trên dev và `0.416` trên test.
- **`rrf_k`, số ứng viên và tham số BM25** (`k1 = 1.5`, `b = 0.75`) giữ mặc định, không dò trên dev.
- **Nên chuyển sang sparse vector của Qdrant** khi corpus lên tới hàng trăm nghìn chunk, hoặc khi nhiều tiến trình cần dùng chung một chỉ mục.
- **Hướng chưa thử:** tách âm tiết kèm cặp âm tiết liền nhau (`loạn thần` thành một token), để giữ được tên rối loạn mà không cần bộ tách từ.

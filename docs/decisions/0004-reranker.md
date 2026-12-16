# 0004. Reranker (cross-encoder) và cấu hình mặc định khi chat

- **Trạng thái:** Chấp nhận (16/12/2026)
- **Cấu hình:**
  - `configs/retrieval/e4b_rerank_vi.yaml`;
  - `configs/retrieval/rag_v02.yaml` (đo chất lượng);
  - `configs/retrieval/rag_v02_dense.yaml` (chat trên CPU).

## Bối cảnh
- Hybrid (ADR 0003) phủ rộng hơn dense nhưng không xếp hạng tốt hơn.
- Câu lời kể vẫn là nhóm yếu nhất, và chunk "hút" truy vấn vẫn lọt top-3.
- Cross-encoder chấm riêng từng cặp (câu hỏi, chunk), nên thứ hạng không phụ thuộc vào việc chunk có mặt ở cả hai nhánh hay không.
- **Ràng buộc:** chạy trên CPU, máy có 16 GB RAM.
- **Ngân sách độ trễ chốt trước khi đo:** p50 của bước rerank không quá `3 s` mỗi câu thì mới được bật mặc định khi chat.

## Phương án đã cân nhắc
1. **Không rerank** (dense `e2b`).
2. **`BAAI/bge-reranker-v2-m3`:** 568M tham số, đa ngữ.
3. **`AITeamVN/Vietnamese_Reranker`:** fine-tune từ `bge-reranker-v2-m3` trên khoảng 1.1 triệu bộ ba tiếng Việt, cùng tác giả với embedding v2.
4. **Không đo** reranker thứ ba hay bản lượng tử hóa int8, vì mỗi phương án là thêm một lần thử trên dev.

**Nguồn và số ứng viên** được chốt trước khi chạy reranker, vì reranker không cứu được câu có chunk đúng nằm ngoài N ứng viên đầu. Bảng dưới là số câu (trên 61 câu dev) có chunk đúng trong N ứng viên đầu:

| Nguồn ứng viên | N = 10 | N = 20 | N = 30 |
|---|---:|---:|---:|
| dense (`e2b`) | 55 | 57 | 57 |
| hybrid âm tiết | 57 | 58 | 59 |

Quy tắc chọn: lấy phương án rẻ nhất mà độ phủ kém phương án tốt nhất không quá 1 câu. Kết quả là **hybrid, 20 ứng viên**.

## Kết quả đo (dev, 61 câu trong phạm vi)

| Chỉ số | `e2b` (dense) | `bge-reranker-v2-m3` | Δ (CI 95% theo cặp) | `Vietnamese_Reranker` | Δ (CI 95% theo cặp) |
|---|---:|---:|---|---:|---|
| Hit@5 | 85.2% | 90.2% | +4.9% [+0.0%, +11.5%] | 93.4% | **+8.2%** [+1.6%, +16.4%] |
| MRR@10 | 0.7706 | 0.7842 | +0.0137 [-0.0574, +0.0929] | 0.8262 | +0.0557 [-0.0130, +0.1443] |
| EvRecall@5 | 80.3% | 84.4% | +4.1% [-0.3%, +9.3%] | 85.8% | **+5.5%** [+0.3%, +11.8%] |
| Hit@5 `lay_symptom` (26 câu) | 69.2% | 80.8% | +11.5% [+0.0%, +23.1%] | 84.6% | **+15.4%** [+3.9%, +30.8%] |
| p50 thời gian truy xuất trên CPU | 0.19 s | 13.5 s | | 13.7 s | |

- **Tiêu chí** như ADR 0003, cùng mốc `e2b`.
- **`Vietnamese_Reranker` đạt:** CI của ΔHit@5 nằm hẳn trên 0 và MRR@10 không giảm. Kết quả vẫn đạt khi hiệu chỉnh cho 2 lần so sánh (CI 97.5%, bootstrap 10000 lần).
- **`bge-reranker-v2-m3` không đạt:** cận dưới CI của ΔHit@5 bằng 0.
- **So cặp trực tiếp hai reranker chưa phân định được:** ΔMRR@10 là `+0.0420` [-0.0280, +0.1112].
- **Tác động của reranker:**
  - đẩy chunk "hút" truy vấn khỏi top-3 (`Ỉa đùn`: từ 5/26 xuống 0/26 câu lời kể);
  - sửa các câu `lookup` mà RRF làm xuống hạng;
  - làm trượt 1 câu (`g072`).

## Kiểm chứng trên tập test
- Cấu hình cuối `rag_v02` gồm chunk theo cấu trúc, embedding v2, 20 ứng viên hybrid và `Vietnamese_Reranker`. So theo cặp với `B0` trên 41 câu test:
  - Hit@1: `43.9% → 75.6%` (+31.7% [+17.1%, +46.3%]);
  - Hit@5: `75.6% → 90.2%` (+14.6% [-2.4%, +29.3%]);
  - MRR@10: `0.585 → 0.821` (+0.236 [+0.119, +0.349]).
- Đây là tác động gộp của mọi thay đổi truy xuất; phần riêng của reranker chưa được đo trên test.
- Hit@5 của `rag_v02` giảm từ dev sang test (`93.4% → 90.2%`), tương tự mức giảm của `B0` (`78.7% → 75.6%`).

## Quyết định
- **Đo chất lượng:** cấu hình `rag_v02` dùng `AITeamVN/Vietnamese_Reranker` chấm lại 20 ứng viên hybrid.
- **Không bật reranker khi chat trên CPU,** vì p50 khoảng `13.7 s` mỗi câu trên dev và `11.3–11.8 s` trên test, đều vượt xa ngân sách `3 s`.
- **Cấu hình chat mặc định `rag_v02_dense`:**
  - dùng truy xuất dense `e2b`, vì khi không có reranker thì dense vẫn tốt nhất (ADR 0003);
  - giữ prompt `qa_answer.v2` và ngưỡng từ chối `0.33`.
- **Bật lại reranker** khi chạy trên GPU.

## Hệ quả
- **Truy xuất khi chat kém hơn cấu hình đo chất lượng:** trên dev, Hit@5 là `85.2%` so với `93.4%`, riêng `lay_symptom` là `69.2%` so với `84.6%`. Chưa chạy generation riêng cho `rag_v02_dense`.
- **Hai cấu hình từ chối giống hệt nhau:** cổng từ chối của `rag_v02_dense` và `rag_v02` cùng so cosine top-1 của dense, nên cho cùng quyết định từ chối trên cả 120 câu golden.
- **Tài nguyên khi bật reranker:** nạp thêm khoảng 2.3 GB trọng số vào cùng tiến trình với embedding (cũng khoảng 2.3 GB). Trên máy 16 GB nên có khoảng 6 GB RAM trống trước khi chạy.
- **Không dùng điểm reranker làm ngưỡng từ chối:** với ngưỡng vừa đủ loại cả 8 câu `near_domain` trên dev, điểm `Vietnamese_Reranker` loại nhầm 28/61 câu trong phạm vi, còn cosine dense chỉ loại nhầm 14/61.
- **Hướng giảm độ trễ chưa thử:** lượng tử hóa int8, giảm còn 10 ứng viên (hybrid 10 phủ 57/61 câu), dùng reranker nhỏ hơn. Mỗi hướng phải đo lại trên dev.

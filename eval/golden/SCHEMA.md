# Đặc tả Golden Set (`golden_v1`)

Tài liệu này mô tả cấu trúc bộ câu hỏi đánh giá chuẩn (`eval/golden/golden_v1.yaml`), từ điển nhãn (`eval/golden/labels_v1.yaml`) và quy tắc tách tập (`eval/golden/split_v1.json`) của dự án **MindCare-VI**.

## 1. Cấu trúc các file trong `eval/golden/`

| File | Vai trò | Cách tạo |
|---|---|---|
| `eval/golden/labels_v1.yaml` | Từ điển nhóm chương, mã rối loạn và số trang tương ứng | Tự viết và bổ sung dần |
| `eval/golden/golden_v1.yaml` | Danh sách câu hỏi đánh giá kèm nguồn chuẩn, trích dẫn bằng chứng và đáp án tham chiếu | Tự viết / biên tập trực tiếp |
| `eval/golden/split_v1.json` | Danh sách `id` chia cố định 2 tập `dev` và `test` theo rối loạn | Sinh 1 lần bằng `scripts/check_golden.py --make-split` |

## 2. Cấu trúc mỗi câu hỏi (`GoldenItem`)

| Trường | Kiểu / Giá trị | Bắt buộc | Ghi chú |
|---|---|---|---|
| `id` | Chuỗi (`g001`, `g002`, ...) | Có | Mã định danh duy nhất, không đổi sau khi tạo. |
| `type` | `lookup` \| `lay_symptom` \| `differential` \| `out_of_scope` | Có | 4 nhóm câu hỏi: tra cứu tiêu chuẩn, lời kể đời thường, chẩn đoán phân biệt, ngoài phạm vi. |
| `question` | Chuỗi (≥ 5 ký tự) | Có | Câu hỏi tự nhiên như người dùng thực tế. |
| `gold_sources` | Danh sách `{disorder, section, evidence}` | Có | **Rỗng** với `out_of_scope`; **≥ 1 phần tử** với 3 loại còn lại. `disorder` khớp với `labels_v1.yaml`. |
| `reference_answer` | Chuỗi (≥ 5 ký tự) | Có | 1–3 câu tóm tắt ý chính. Với câu `out_of_scope`, mô tả hành vi từ chối chuẩn. |
| `oos_kind` | `near_domain` \| `off_domain` \| `null` | Theo điều kiện | **Bắt buộc** với `out_of_scope` và **phải là `null`** với các loại khác (`near_domain`: thuộc tâm thần nhưng ngoài tài liệu; `off_domain`: không liên quan). |
| `author` | `human` \| `llm_edited` | Có | Nguồn tạo câu hỏi (tự viết hoặc biên tập từ bản nháp). |
| `notes` | Chuỗi | Không | Ghi chú bổ sung. |

## 3. Từ điển nhãn (`labels_v1.yaml`)

Mỗi phần tử trong `gold_sources` gồm:
- **`disorder`**: mã ngắn không dấu của rối loạn (ví dụ: `mdd`, `gad`, `panic`, `ocd`, `ptsd`).
- **`section`**: thuộc 1 trong 6 loại mục:
  - `criteria`: tiêu chuẩn chẩn đoán (A, B, C...)
  - `specifiers`: biệt định tiến triển, mức độ
  - `differential`: chẩn đoán phân biệt
  - `notes`: lưu ý, ghi chú lâm sàng đứng riêng. Dòng "Lưu ý/Chú ý/Ghi chú" nằm giữa danh sách tiêu chuẩn thì tính là `criteria`.
  - `coding`: mã số bệnh
  - `other`: nội dung khác

## 4. Quy tắc trích dẫn bằng chứng (`evidence`)

`evidence` dùng để nhận diện chunk liên quan một cách độc lập với chiến lược chia chunk (so sánh công bằng giữa mọi cấu hình):

1. Chép từ văn bản sạch `data/interim/dsm5_cleaned.jsonl` (dùng `scripts/check_golden.py --find "<cụm từ>"` để tra nhanh).
2. Mỗi `gold_source` có **1–3 trích dẫn**, độ dài **4–25 âm tiết** (khuyến nghị **6–12 âm tiết** để không bị cắt ngang qua ranh giới chunk).
3. Mỗi trích dẫn (sau chuẩn hóa NFC, chữ thường, gộp khoảng trắng) phải xuất hiện **đúng 1 lần** trong toàn bộ văn bản sạch.

## 5. Quy tắc tách tập và đóng băng phiên bản

- **Tách `dev` / `test` (`split_v1.json`):** nhóm theo rối loạn chính (`gold_sources[0].disorder`) để mọi câu của cùng một rối loạn nằm về một phía, tránh rò rỉ dữ liệu. Nhóm `out_of_scope` chia riêng theo cùng tỷ lệ (mặc định 40% `test`).
- **Đóng băng phiên bản:** `golden_v1` đóng băng ngay lần chạy kiểm thử đầu tiên trên tập `test`; mọi thay đổi sau đó phải tạo `golden_v2` kèm `split_v2` và đo lại baseline.

# 0001. Chunking theo cấu trúc tài liệu DSM-5

- **Trạng thái:** Chấp nhận (14/12/2026)
- **Cấu hình:** `configs/ingestion/e1_structural.yaml`, `configs/retrieval/e1_structural.yaml`

## Bối cảnh
Baseline `B0` cắt văn bản theo 512 token (`TokenTextSplitter`, overlap 20). Danh sách tiêu chuẩn chẩn đoán bị cắt ngang giữa hai chunk, đầu chunk thường mất tên rối loạn, và chunk không mang metadata rối loạn hay loại mục. Trên tập dev, câu tra cứu có nêu tên bệnh vẫn để chunk đúng ở hạng 7–8 (`g001`, `g038`), và câu trả lời không trích được nguồn theo tên rối loạn.

## Phương án đã cân nhắc
1. **Giữ cắt theo token 512** — đơn giản, nhưng không giải quyết được cả hai vấn đề trên.
2. **Chunk theo cấu trúc, tối đa 512 token** — tách theo chương → rối loạn → mục con → loại mục; khối dài cắt theo ranh giới tiêu chuẩn, rồi mục con, câu là phương án cuối; phần sau lặp lại dòng mở đầu tiêu chuẩn; mỗi chunk mở đầu bằng dòng `<rối loạn> – <tên mục>`. **(chọn)**
3. **Chunk theo cấu trúc, giữ nguyên mọi tiêu chuẩn** — không cắt danh sách triệu chứng, nhưng tiêu chuẩn dài nhất khoảng 2000 token nên vector bị loãng và token ngữ cảnh tăng mạnh. Không đo.

## Kết quả đo (dev, 61 câu trong phạm vi, cùng `bge-m3` trên Qdrant)

| Chỉ số | Token 512 (`B0`) | Theo cấu trúc (`E1`) | Δ (CI 95% theo cặp) |
|---|---:|---:|---|
| Hit@1 | 44.3% | 63.9% | +19.7% [+6.6%, +34.4%] |
| Hit@5 | 78.7% | 82.0% | +3.3% [-6.6%, +13.1%] |
| MRR@10 | 0.5917 | 0.7107 | +0.1189 [+0.0235, +0.2155] |
| Token@5 | 2280.1 | 1894.8 | -385.3 [-480.5, -290.8] |

- Cải thiện không đến từ chunk dài hơn: ngữ cảnh top-5 ngắn hơn 17%.
- Không tính dòng tiêu chuẩn lặp lại khi xác định chunk liên quan, ΔMRR@10 còn `+0.096` [-0.001, +0.191].
- Câu tra cứu (`lookup`) tăng từ 81.8% lên 100%; câu kể triệu chứng (`lay_symptom`) giảm từ 65.4% xuống 61.5%.

## Quyết định
Dùng chunk theo cấu trúc (phương án 2) cho các thử nghiệm truy xuất tiếp theo.

## Hệ quả
- Chunk mang `disorder`, `subsection`, `section_type` và trang của chính các dòng trong chunk, nên câu trả lời trích được nguồn dạng `Rối loạn trầm cảm chủ yếu, Tiêu chuẩn chẩn đoán, tr. 36`.
- Cần collection riêng cho mỗi cách chunk; `index_meta.json` lưu `processed_sha256` để chặn dùng collection lệch với file chunk.
- Golden set giữ nguyên vì trích dẫn độc lập với cách chunk; 268/269 trích dẫn nằm trọn trong một chunk (`g005` vắt qua ranh giới hai mục).
- Chunk theo cấu trúc không cải thiện nhóm `lay_symptom`; phần này cần embedding tốt hơn, hybrid search hoặc reranker.

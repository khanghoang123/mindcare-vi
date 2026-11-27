# MindCare-VI — Trợ lý sàng lọc sức khỏe tinh thần (RAG + Agent)

> **Lưu ý:** Đây là dự án nghiên cứu và thực hành kỹ thuật RAG + AI Agent tiếng Việt. Hệ thống chỉ hỗ trợ lắng nghe và cung cấp thông tin tham khảo từ tài liệu chuyên môn, **không** thay thế chẩn đoán hay điều trị của bác sĩ, chuyên gia tâm lý.

## 1. Yêu cầu môi trường

- Python `3.12+`
- [`uv`](https://docs.astral.sh/uv/) để quản lý môi trường và lockfile

## 2. Cài đặt nhanh

```bash
# 1. Cài dependencies và dev tools
uv sync --extra dev

# 2. Tạo file biến môi trường từ bản mẫu
cp .env.example .env
```

Điền khóa API miễn phí vào file `.env`:
- **`GROQ_API_KEY`** (https://console.groq.com/keys) — mặc định làm model sinh (`LLM_PROFILE=groq`, model `openai/gpt-oss-120b`).
- **`GEMINI_API_KEY`** (https://aistudio.google.com/apikey) — dùng làm model giám khảo tách biệt khi chạy đánh giá (`gemini-3.5-flash-lite`).
- **`HF_TOKEN`** *(tùy chọn)* — token quyền `Read` trên Hugging Face để tắt cảnh báo unauthenticated khi tải `BAAI/bge-m3`.

> **Lưu ý:** Chạy đánh giá (`scripts/run_eval.py`) bắt buộc cần **cả `GROQ_API_KEY` lẫn `GEMINI_API_KEY`** vì hệ thống thiết kế model giám khảo luôn khác model sinh để tránh thiên vị bản thân.

## 3. Chuẩn bị dữ liệu (Không commit vào Git)

Vì lý do bản quyền, tài liệu DSM-5 không nằm trong repository. Đặt file tài liệu nguồn PDF vào thư mục:

```text
data/raw/
```

## 4. Chạy Pipeline Offline (Làm sạch & Dựng Index)

```bash
# 1. Làm sạch dữ liệu thô -> data/interim/dsm5_cleaned.{jsonl,txt}
uv run python scripts/clean_data.py

# 2. Tách đoạn B0 (512 tokens) + Embedding BAAI/bge-m3 + Lưu VectorStoreIndex
uv run --env-file .env python scripts/build_index.py --config configs/ingestion/b0_token512.yaml
```

## 5. Chạy Pipeline Online (Hỏi đáp RAG, Agent & Đánh giá Baseline)

*(Mẹo: sau khi đã tải sẵn `BAAI/bge-m3` về máy, có thể đặt biến môi trường `HF_HUB_OFFLINE=1` để nạp offline nhanh hơn).*

```bash
# 1. Hỏi đáp trực tiếp 1 câu kèm bảng đoạn nguồn và độ trễ
uv run --env-file .env python scripts/ask.py "Tiêu chuẩn chẩn đoán rối loạn trầm cảm chủ yếu là gì?"

# 2. Trò chuyện nhiều lượt với FunctionAgent (có 2 tool: lookup_dsm5 & save_session_note)
#    Hỗ trợ lệnh /reset (tạo phiên mới) và /exit (thoát)
uv run --env-file .env python scripts/chat_cli.py

# 3. Chạy đánh giá Baseline B0 (Correctness, Faithfulness, Relevancy)
#    Kết quả xuất ra eval/reports/ (đã được .gitignore chặn)
uv run --env-file .env python scripts/run_eval.py --sample 30 --seed 42 --delay 1
```

## 6. Kết quả Baseline `v0.1-baseline` (`b0_dense_top3`, `n = 30`)

| Chỉ số | Kết quả | Ghi chú |
|---|---|---|
| **Correctness** | `4.3333 / 5.0` | Model sinh `openai/gpt-oss-120b` (Groq) / Giám khảo `gemini-3.5-flash-lite` (Gemini) |
| **Faithfulness** | `1.0000 / 1.0` | Chấm trên 30/30 câu hợp lệ (0 câu bị từ chối, 0 câu `score=None`) |
| **Relevancy** | `0.9667 / 1.0` | 29/30 câu đạt |
| **Độ trễ trả lời** | `p50 = 7342 ms` / `p95 = 12467 ms` | Chạy tuần tự với `--delay 1` |

> **Lưu ý về độ tin cậy của số đo baseline:** Bộ 30 câu hỏi và đáp án tham chiếu ở mốc này được sinh tự động trực tiếp từ từng chunk bởi model giám khảo (nên dễ trùng từ khóa gốc), đồng thời `FaithfulnessEvaluator` mặc định chấm nhị phân `YES/NO` khá thoáng — vì vậy điểm `1.0000` chỉ mang tính tham chiếu khởi điểm, chưa phản ánh chất lượng truy xuất thực tế trên câu hỏi người dùng độc lập.

Chi tiết phân tích lỗi và lộ trình cải tiến xem tại [docs/weekly_log.md](docs/weekly_log.md).

## 7. Kiểm tra chất lượng code

```bash
uv run ruff check .
uv run ruff format --check .
```

# MindCare-VI — Trợ lý sàng lọc sức khỏe tinh thần (RAG + Agent)

> **Lưu ý:** Đây là dự án nghiên cứu và thực hành kỹ thuật RAG + AI Agent tiếng Việt. Hệ thống chỉ hỗ trợ lắng nghe và cung cấp thông tin tham khảo từ tài liệu chuyên môn, **không** thay thế chẩn đoán hay điều trị của bác sĩ, chuyên gia tâm lý.

## 1. Yêu cầu môi trường

- Python `3.12+`
- [`uv`](https://docs.astral.sh/uv/) để quản lý môi trường và lockfile
- Docker Desktop: chỉ cần cho các cấu hình dùng Qdrant (ví dụ `configs/retrieval/b0_dense_top3_qdrant.yaml`)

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

# 2. Tách đoạn B0 (512 tokens) + Embedding BAAI/bge-m3 + Lưu VectorStoreIndex ra đĩa
#    (--config nhận file cấu hình retrieval trong configs/retrieval/)
uv run --env-file .env python scripts/build_index.py --config configs/retrieval/b0_dense_top3.yaml

# 3. Với cấu hình dùng Qdrant: bật Qdrant bằng Docker (hoặc make qdrant-up) rồi dựng collection
docker compose up -d qdrant
uv run --env-file .env python scripts/build_index.py --config configs/retrieval/b0_dense_top3_qdrant.yaml
```

Thêm `--rebuild` để tách đoạn và tính embedding lại từ đầu. Qdrant chỉ mở cổng cho máy này, tại `http://127.0.0.1:6333` (biến `QDRANT_URL` trong `.env`).

## 5. Chạy Pipeline Online (Hỏi đáp RAG, Agent & Đánh giá Baseline)

*(Mẹo: sau khi đã tải sẵn `BAAI/bge-m3` về máy, có thể đặt biến môi trường `HF_HUB_OFFLINE=1` để nạp offline nhanh hơn).*

```bash
# 1. Hỏi đáp trực tiếp 1 câu kèm bảng đoạn nguồn và độ trễ
uv run --env-file .env python scripts/ask.py "Tiêu chuẩn chẩn đoán rối loạn trầm cảm chủ yếu là gì?"

# 2. Trò chuyện nhiều lượt với FunctionAgent (có 2 tool: lookup_dsm5 & save_session_note)
#    Hỗ trợ lệnh /reset (tạo phiên mới) và /exit (thoát)
uv run --env-file .env python scripts/chat_cli.py

# 3. Kiểm tra tính hợp lệ của bộ Golden Set (120 câu)
uv run python scripts/check_golden.py --config configs/retrieval/b0_dense_top3.yaml

# 4. Chạy đánh giá Retrieval trên tập dev (chạy offline, không tốn API key)
uv run python scripts/run_eval.py --config configs/retrieval/b0_dense_top3.yaml --split dev --metrics retrieval

# 5. Chạy đánh giá Generation trên tập dev (có cache JSONL & hỗ trợ --resume)
uv run --env-file .env python scripts/run_eval.py --config configs/retrieval/b0_dense_top3.yaml --split dev --metrics generation --judge-config configs/eval/judge_v1.yaml --delay 1
```

## 6. Kết quả Đánh giá Baseline (`b0_dense_top3`)

Đo trên bộ Golden Set độc lập `golden_v1` (120 câu; model sinh `openai/gpt-oss-120b`, giám khảo `gemini-3.5-flash-lite` tại `temp = 0.0` theo [configs/eval/judge_v1.yaml](configs/eval/judge_v1.yaml)):

| Tập | n (in/oos) | Hit@5 (95% CI) | MRR@10 | nDCG@10 | EvRecall@5 | Correctness | Faithfulness (`claims`) | Từ chối OOS |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`dev`** | 61 / 11 | **78.7%** `[67.2%, 88.5%]` | 0.5917 | 0.6147 | 69.8% | 4.16 / 5.0 | **89.4%** (đạt 100%: 74.6%) | 11/11 (100%) |
| **`test`** | 41 / 7 | **75.6%** `[61.0%, 87.8%]` | 0.5853 | 0.6078 | 64.0% | 4.54 / 5.0 | **87.2%** (đạt 100%: 73.2%) | 7/7 (100%) |

- Điểm nghẽn chính của B0 là nhóm lời kể đời thường `lay_symptom` (`Hit@5 = 65.4%` trên `dev`, `62.5%` trên `test`), với **13/16 câu sai trên `dev`** bắt nguồn từ lỗi truy xuất trượt.
- *(Mốc sơ bộ `v0.1-baseline` trước đó trên 30 câu tự sinh đạt `Correctness 4.33/5`, `Faithfulness 1.0`, `Relevancy 0.97` — cao hơn do trùng từ khóa nguồn và chấm `YES/NO` thoáng.)*
- Chi tiết phương pháp và bảng theo loại câu xem tại [eval/README.md](eval/README.md), [eval/results/ablation.md](eval/results/ablation.md) và [docs/weekly_log.md](docs/weekly_log.md).

## 7. Kiểm tra chất lượng code

```bash
uv run ruff check .
uv run ruff format --check .
```

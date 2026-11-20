# MindCare-VI — Trợ lý sàng lọc sức khỏe tinh thần (RAG + Agent)

> **Lưu ý:** Đây là dự án học tập và nghiên cứu kỹ thuật RAG + AI Agent. Hệ thống chỉ hỗ trợ lắng nghe và sàng lọc tham khảo, **không** thay thế chẩn đoán hay điều trị của bác sĩ, chuyên gia tâm lý.
>
> **Nguồn tham khảo ban đầu:** Tài liệu hướng dẫn LlamaIndex AIO 2024 (*AI VIET NAM*), được tái thiết kế và mở rộng thành hệ thống hoàn chỉnh với đánh giá định lượng, lớp an toàn 2 tầng, backend FastAPI và serving vLLM.

## 1. Yêu cầu môi trường

- Python `3.12` (tối thiểu `>= 3.11`)
- [`uv`](https://docs.astral.sh/uv/) để quản lý môi trường và lockfile

## 2. Cài đặt nhanh (Tuần 1 — Baseline)

```bash
# 1. Cài dependencies và dev tools
uv sync --extra dev

# 2. Tạo file biến môi trường từ bản mẫu và điền API key miễn phí (Groq / Gemini)
cp .env.example .env
```

## 3. Chuẩn bị dữ liệu (Không commit vào Git)

Vì lý do bản quyền, tài liệu DSM-5 không nằm trong repository. Đặt file tài liệu nguồn của bạn vào thư mục:

```text
data/raw/
```

## 4. Chạy pipeline Tuần 1

```bash
# Làm sạch dữ liệu thô -> data/interim/
uv run python scripts/clean_data.py

# Tách đoạn B0 + Embedding + Lưu VectorStoreIndex
uv run python scripts/build_index.py --config configs/ingestion/b0_token512.yaml

# Kiểm tra chất lượng code và unit test
uv run ruff check .
uv run pytest
```

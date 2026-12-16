# MindCare-VI — Trợ lý sàng lọc sức khỏe tinh thần (RAG + Agent)

Hỏi đáp tiếng Việt có trích nguồn trên tài liệu DSM-5, kèm agent trò chuyện nhiều lượt và bộ đánh giá trên golden set 120 câu.

> **Lưu ý:** dự án nghiên cứu, chỉ cung cấp thông tin tham khảo, **không** thay thế chẩn đoán hay điều trị của bác sĩ, chuyên gia tâm lý.

## 1. Cài đặt

Cần Python `3.12+`, [`uv`](https://docs.astral.sh/uv/) và Docker (cho Qdrant).

```bash
make setup
cp .env.example .env
```

Điền vào `.env`:
- `GROQ_API_KEY`: model sinh `openai/gpt-oss-120b`.
- `GEMINI_API_KEY`: model giám khảo `gemini-3.5-flash-lite`, chỉ cần khi chấm generation.
- `HF_TOKEN` *(tùy chọn)*: tải model từ Hugging Face.

Tài liệu DSM-5 không có trong repo (bản quyền): đặt file PDF vào `data/raw/`.

## 2. Chạy

Các lệnh nhận `RETRIEVAL_CONFIG=<file trong configs/retrieval/>`; cấu hình đang dùng là `e2b_vi_embedding_v2.yaml`. Thêm cờ cho script bằng `ARGS="..."`.

```bash
# Làm sạch dữ liệu, bật Qdrant, dựng index (ARGS=--rebuild để dựng lại từ đầu)
make clean-data
make qdrant-up
make index RETRIEVAL_CONFIG=configs/retrieval/e2b_vi_embedding_v2.yaml

# Hỏi một câu, hoặc trò chuyện với agent (/reset, /exit)
make ask RETRIEVAL_CONFIG=configs/retrieval/e2b_vi_embedding_v2.yaml Q="Tiêu chuẩn chẩn đoán rối loạn trầm cảm chủ yếu là gì?"
make chat RETRIEVAL_CONFIG=configs/retrieval/e2b_vi_embedding_v2.yaml

# Đánh giá trên dev: retrieval (không tốn API), generation (có cache, --resume khi gặp 429)
make eval RETRIEVAL_CONFIG=configs/retrieval/e2b_vi_embedding_v2.yaml
make eval METRICS=generation ARGS="--judge-config configs/eval/judge_v1.yaml --delay 1"

# So theo cặp hai cấu hình (bootstrap CI 95%)
make compare BASE=e1_structural NEW=e2b_vi_embedding_v2

# Kiểm tra code
make lint
```

## 3. Kết quả

### Baseline `b0_dense_top3`

| Tập | n (in/oos) | Hit@5 (CI 95%) | MRR@10 | EvRecall@5 | Correctness | Faithfulness | Từ chối OOS |
|---|---|---|---:|---:|---:|---:|---|
| `dev` | 61 / 11 | 78.7% [67.2, 88.5] | 0.592 | 69.8% | 4.16 / 5 | 89.4% | 11/11 |
| `test` | 41 / 7 | 75.6% [61.0, 87.8] | 0.585 | 64.0% | 4.54 / 5 | 87.2% | 7/7 |

Điểm nghẽn là câu kể triệu chứng đời thường (`lay_symptom`: Hit@5 65.4% trên dev), 13/16 câu sai trên dev do truy xuất trượt.

### Thử nghiệm truy xuất trên `dev` (61 câu trong phạm vi)

| | Thay đổi | Hit@5 | MRR@10 | ΔHit@5 (CI 95%) | ΔMRR@10 (CI 95%) | EvRecall@5 | Token@5 |
|---|---|---:|---:|---|---|---:|---:|
| B0 | Token 512 + bge-m3 | 78.7% | 0.592 | — | — | 69.8% | 2280 |
| E1 | Chunk theo cấu trúc | 82.0% | 0.711 | +3.3% [−6.6, 13.1] | +0.119 [0.024, 0.216] | 75.4% | 1895 |
| E2 | E1 + Vietnamese_Embedding | 78.7% | 0.659 | −3.3% [−11.5, 4.9] | −0.052 [−0.124, 0.017] | 73.8% | 1856 |
| E2b | E1 + Vietnamese_Embedding_v2 | 85.2% | 0.771 | +3.3% [0.0, 8.2] | +0.060 [0.007, 0.121] | 80.3% | 1851 |
| E3a | E2b + BM25 âm tiết (RRF) | 86.9% | 0.767 | +1.6% [−6.6, 9.8] | −0.003 [−0.086, 0.075] | 79.2% | 1973 |
| E3b | E2b + BM25 theo từ (RRF) | 83.6% | 0.753 | −1.6% [−9.8, 4.9] | −0.018 [−0.087, 0.059] | 76.0% | 1930 |
| E4a | E3a + bge-reranker-v2-m3 (20 ứng viên) | 90.2% | 0.784 | +4.9% [0.0, 11.5] | +0.014 [−0.057, 0.093] | 84.4% | 1932 |
| **E4b** | **E3a + Vietnamese_Reranker (20 ứng viên)** | **93.4%** | **0.826** | +8.2% [1.6, 16.4] | +0.056 [−0.013, 0.144] | **85.8%** | 1863 |

- Δ so theo cặp với dòng mốc: E1 so với B0; E2 và E2b so với E1; E3a, E3b, E4a, E4b so với E2b.
- Chỉ giữ thay đổi khi CI 95% của ΔHit@5 hoặc ΔMRR@10 nằm hẳn trên 0:
  - hybrid (E3) không thay được E2b;
  - reranker `Vietnamese_Reranker` (E4b) đạt nhờ ΔHit@5;
  - `bge-reranker-v2-m3` (E4a) chưa đạt.
- Số dev dùng để chọn cấu hình; tập test chỉ đo một lần cho cấu hình cuối.
- Reranker chạy trên CPU mất khoảng 13.7 s mỗi câu (p50; E2b mất 0.19 s), nên chỉ bật trong cấu hình đo chất lượng. Các lệnh ở mục 2 dùng E2b.

Chi tiết: [eval/README.md](eval/README.md) (phương pháp), [ablation.md](eval/results/ablation.md) (đủ chỉ số), [ADR 0001](docs/decisions/0001-structural-chunking.md), [ADR 0002](docs/decisions/0002-embedding-choice.md), [weekly_log](docs/weekly_log.md).

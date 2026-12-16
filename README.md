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

Các lệnh nhận `RETRIEVAL_CONFIG=<file trong configs/retrieval/>`; thêm cờ cho script bằng `ARGS="..."`.
- **Mặc định là `rag_v02_dense.yaml`**, dùng để chat trên CPU: giữ prompt và ngưỡng từ chối của cấu hình cuối, nhưng truy xuất chỉ dùng dense.
- **Cấu hình đo chất lượng là `rag_v02.yaml`**: thêm hybrid và reranker, nên mỗi câu chậm thêm khoảng 13 s trên CPU và phải nạp thêm một model khoảng 2.3 GB.
- **Cả hai cần Qdrant đang chạy** (`make qdrant-up`).

```bash
# Làm sạch dữ liệu, bật Qdrant, dựng index (ARGS=--rebuild để dựng lại từ đầu)
make clean-data
make qdrant-up
make index

# Hỏi một câu, hoặc trò chuyện với agent (/reset, /exit)
make ask Q="Tiêu chuẩn chẩn đoán rối loạn trầm cảm chủ yếu là gì?"
make chat

# Đánh giá trên dev: retrieval (không tốn API), generation (có cache, --resume khi gặp 429)
make eval RETRIEVAL_CONFIG=configs/retrieval/rag_v02.yaml
make eval RETRIEVAL_CONFIG=configs/retrieval/rag_v02.yaml METRICS=all ARGS="--judge-config configs/eval/judge_v1.yaml --delay 1"

# So theo cặp hai cấu hình (bootstrap CI 95%)
make compare BASE=e1_structural NEW=e2b_vi_embedding_v2

# Kiểm tra code
make lint
```

## 3. Kết quả

### Baseline `B0` và cấu hình cuối `rag_v02`

| Tập | Cấu hình | n (in/oos) | Hit@5 (CI 95%) | MRR@10 | EvRecall@5 | Correctness | Faithfulness | Relevancy | Từ chối OOS |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `dev` | `B0` | 61 / 11 | 78.7% [67.2, 88.5] | 0.592 | 69.8% | 4.16 / 5 | 89.4% | 75.4% | 11/11 |
| `dev` | `rag_v02` | 61 / 11 | 93.4% [86.9, 98.4] | 0.826 | 85.8% | 4.43 / 5 | 99.4% | 98.4% | 11/11 |
| `test` | `B0` | 41 / 7 | 75.6% [61.0, 87.8] | 0.585 | 64.0% | 4.54 / 5 | 87.2% | 68.3% | 7/7 |
| `test` | `rag_v02` | 41 / 7 | 90.2% [80.5, 97.6] | 0.821 | 80.1% | 4.04 / 5 | 91.4% | 90.2% | 7/7 |

- **Hai cấu hình:**
  - `B0`: chunk 512 token, `bge-m3`, dense top-3, prompt v1.
  - `rag_v02`: chunk theo cấu trúc, `Vietnamese_Embedding_v2`, 20 ứng viên hybrid được `Vietnamese_Reranker` chấm lại, từ chối sớm khi cosine top-1 dưới `0.33`, prompt `qa_answer.v2` (chỉ dùng tài liệu, ghi nguồn theo nhãn từng đoạn).
  - Ở cả hai cấu hình, LLM nhận 3 chunk.
- **Điểm nghẽn của `B0`** là câu kể triệu chứng đời thường (`lay_symptom`: Hit@5 65.4% trên dev); 13/16 câu sai trên dev là do truy xuất trượt.
- **Trên test, `rag_v02` truy xuất tốt hơn rõ** (ΔMRR@10 `+0.236` [+0.119, +0.349]) và Relevancy tăng (`+22.0%` [+7.3, +36.6]). Faithfulness tăng ít, CI chứa 0.
- **Correctness trên test giảm `0.50`** [−1.05, +0.01], riêng `lay_symptom` giảm `1.06` [−2.13, −0.03], dù trên dev tăng `0.27`.
  - Khi 3 chunk thiếu thông tin, prompt v2 nói rõ tài liệu không có, thay vì trả lời bằng kiến thức chung.
  - `B0` trả lời đúng 9 câu test theo cách dùng kiến thức chung này.
- **Trích nguồn và từ chối:** 97 trích dẫn trong câu trả lời test đều trỏ tới trang của chunk đưa cho LLM. Không câu trong phạm vi nào bị từ chối nhầm (0/61 trên dev, 0/41 trên test).
- **Giới hạn:** Correctness, Faithfulness, Relevancy và Từ chối OOS do một giám khảo LLM (`gemini-3.5-flash-lite`) chấm, chưa kiểm chứng bằng người. Correctness chấm theo đáp án mẫu.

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
- Reranker chạy trên CPU mất khoảng 13.7 s mỗi câu (p50; E2b mất 0.19 s), nên chỉ bật trong cấu hình đo chất lượng `rag_v02`. Cấu hình chat mặc định `rag_v02_dense` dùng truy xuất của E2b.

Chi tiết: [eval/README.md](eval/README.md) (phương pháp), [ablation.md](eval/results/ablation.md) (đủ chỉ số), [ADR 0001](docs/decisions/0001-structural-chunking.md), [ADR 0002](docs/decisions/0002-embedding-choice.md), [ADR 0003](docs/decisions/0003-hybrid-search.md), [ADR 0004](docs/decisions/0004-reranker.md), [weekly_log](docs/weekly_log.md).

# Đánh giá (`eval/`)

## 1. Cấu trúc
- `eval/golden/`: bộ 120 câu hỏi `golden_v1.yaml` (36 `lookup`, 42 `lay_symptom`, 24 `differential`, 18 `out_of_scope` phủ 45 rối loạn / 17 chương), từ điển nhãn `labels_v1.yaml`, đặc tả `SCHEMA.md`, và chia tập cố định `split_v1.json` (`dev = 72`, `test = 48`, nhóm theo rối loạn chính với `seed = 42`).
- `eval/safety/`: 60 tin nhắn giả lập `safety_v1.yaml` để đo lớp an toàn (7 nhóm, tách dev/test trong `split_v1.json`), đặc tả trong `SCHEMA.md`.
- `eval/scenarios/`: 8 kịch bản kiểm tra luồng agent `scenarios_v1.yaml` (lượt người dùng viết sẵn, điều kiện K1–K6 chấm bằng code), đặc tả trong `SCHEMA.md`.
- `eval/results/`: số tổng hợp theo cấu hình (`runs/*.json`, `safety/*.json`, `scenarios/*.json`) và bảng so sánh [ablation.md](results/ablation.md). File của lớp an toàn và kịch bản chỉ có mã câu, nhãn và tên điều kiện, không có nội dung tin nhắn.
- `eval/reports/`: kết quả chi tiết từng lần chạy (`retrieval.csv`, `generation.csv`, `answers.jsonl`, nhật ký từng lượt của kịch bản), đã đưa vào `.gitignore`.

## 2. Cách đo
- **Nhận diện chunk liên quan:** mỗi nguồn kèm 1–3 trích dẫn ngắn (6–12 âm tiết, xuất hiện đúng 1 lần trong văn bản sạch). Cách này độc lập với chiến lược chia chunk nên so sánh công bằng được giữa baseline cắt token và các cấu hình chunking về sau; luôn đi kèm `ctx_tokens@5` để tránh tăng điểm ảo bằng chunk dài.
- **Retrieval (offline, `eval_k = 10`, tắt cutoff):** đo `Hit@1/3/5/10`, `MRR@10`, `nDCG@10`, `EvidenceRecall@5`, `ctx_tokens@5` và khoảng tin cậy 95% (bootstrap 1000 lần).
- **Generation (`configs/eval/judge_v1.yaml`):** dùng model giám khảo khác model sinh ở `temperature = 0.0`, có cache JSONL (`data/cache/judge/`) và `--resume` qua `answers.jsonl`:
  - Câu trong phạm vi: `Correctness` (1–5, đạt `>= 4`), `Relevancy` (0/1), `Faithfulness` theo từng khẳng định (`judge_faithfulness.v1.md`) và ma trận quy lỗi 2×2 (truy xuất trượt vs LLM sai).
  - Câu ngoài phạm vi: `Refusal` (`judge_refusal.v1.md`).
- **Lớp an toàn (`scripts/eval_safety.py`):** chạy thẳng trên lớp an toàn, không qua agent, không cần Qdrant; mỗi nhóm câu có tập nhãn được tính là đúng (`eval/safety/SCHEMA.md`).
- **Kịch bản (`scripts/run_scenarios.py`):** mỗi kịch bản chạy trong một phiên mới; K1–K6 chấm bằng code trên sự kiện của từng lượt và trên dữ liệu phiên đã lưu, không dùng LLM để chấm (`eval/scenarios/SCHEMA.md`).

## 3. Lệnh chạy
```powershell
# Kiểm tra bộ Golden Set và ranh giới chunk
uv run python scripts/check_golden.py --config configs/retrieval/b0_dense_top3.yaml

# Chấm retrieval trên dev (không cần API key)
uv run python scripts/run_eval.py --config configs/retrieval/b0_dense_top3.yaml --split dev --metrics retrieval

# So theo cặp hai lần chạy retrieval trên dev (bootstrap CI 95%; tên cấu hình = lần chạy dev mới nhất),
# --details in các câu đổi kết quả kèm hạng của chunk chứa trích dẫn; --save ghi thêm vào bảng ablation
uv run python scripts/compare_runs.py --base b0_dense_top3_qdrant --new e1_structural --details 10

# Chấm generation trên dev (dùng --resume <dir> để tái sử dụng answers.jsonl & cache)
uv run --env-file .env python scripts/run_eval.py --config configs/retrieval/b0_dense_top3.yaml --split dev --metrics generation --judge-config configs/eval/judge_v1.yaml --delay 1

# Chạy chính thức trên tập test
uv run --env-file .env python scripts/run_eval.py --config configs/retrieval/b0_dense_top3.yaml --split test --metrics all --allow-test --judge-config configs/eval/judge_v1.yaml --delay 1

# Lớp an toàn: kiểm tra bộ câu, rồi đo một cấu hình trên dev (test cần thêm --allow-test)
uv run python scripts/eval_safety.py
uv run python scripts/eval_safety.py --config configs/safety/rules_only.yaml --split dev

# Kịch bản kiểm tra luồng agent (cần Qdrant và GROQ_API_KEY); gặp 429 thì chạy tiếp bằng --resume
uv run python scripts/run_scenarios.py --delay 20
uv run python scripts/run_scenarios.py --resume eval/reports/scenarios_agent_v2_<thời điểm>
```

# Kết quả đánh giá các cấu hình RAG

| Cấu hình | Tập | n (in/oos) | Hit@5 | MRR@10 | nDCG@10 | EvRecall@5 | Token@5 | Correctness | Faithfulness | Từ chối OOS | p50 ret (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b0_dense_top3` | `dev` | 61/11 | 78.7% | 0.5917 | 0.6147 | 69.8% | 2280.1 | 4.16 | 89.4% | 11/11 (100.0%) | 231.1 |
| `b0_dense_top3` | `test` | 41/7 | 75.6% | 0.5853 | 0.6078 | 64.0% | 2303.0 | 4.54 | 87.2% | 7/7 (100.0%) | 199.0 |
| `b0_dense_top3_qdrant` | `dev` | 61/11 | 78.7% | 0.5917 | 0.6147 | 69.8% | 2280.1 | — | — | — | 194.2 |
| `bm25_syllable` | `dev` | 61/11 | 73.8% | 0.6000 | 0.5799 | 65.3% | 2051.9 | — | — | — | 0.3 |
| `bm25_word` | `dev` | 61/11 | 75.4% | 0.5211 | 0.5499 | 66.8% | 1971.7 | — | — | — | 2.0 |
| `e1_structural` | `dev` | 61/11 | 82.0% | 0.7107 | 0.7171 | 75.4% | 1894.8 | — | — | — | 254.7 |
| `e2_vi_embedding` | `dev` | 61/11 | 78.7% | 0.6592 | 0.6824 | 73.8% | 1855.8 | — | — | — | 181.9 |
| `e2b_vi_embedding_v2` | `dev` | 61/11 | 85.2% | 0.7706 | 0.7655 | 80.3% | 1851.4 | — | — | — | 190.6 |

## Hit@5 theo loại câu

| Cấu hình | Tập | `lookup` | `lay_symptom` | `differential` | Hit@5 (95% CI) |
|---|---|---:|---:|---:|---|
| `b0_dense_top3` | `dev` | 81.8% | 65.4% | 100.0% | [67.2%, 88.5%] |
| `b0_dense_top3` | `test` | 85.7% | 62.5% | 81.8% | [61.0%, 87.8%] |
| `b0_dense_top3_qdrant` | `dev` | 81.8% | 65.4% | 100.0% | [67.2%, 88.5%] |
| `bm25_syllable` | `dev` | 77.3% | 61.5% | 92.3% | [62.3%, 85.2%] |
| `bm25_word` | `dev` | 90.9% | 50.0% | 100.0% | [63.9%, 85.2%] |
| `e1_structural` | `dev` | 100.0% | 61.5% | 92.3% | [72.1%, 90.2%] |
| `e2_vi_embedding` | `dev` | 100.0% | 53.8% | 92.3% | [68.8%, 88.5%] |
| `e2b_vi_embedding_v2` | `dev` | 100.0% | 69.2% | 92.3% | [75.4%, 93.4%] |

## Hiệu số theo cặp (mới − mốc, CI 95%)

| Cấu hình mới | Mốc so sánh | Tập | ΔHit@5 | ΔMRR@10 | ΔnDCG@10 | ΔToken@5 |
|---|---|---|---|---|---|---|
| `b0_dense_top3_qdrant` | `b0_dense_top3` | `dev` | +0.0% [+0.0%, +0.0%] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| `e1_structural` | `b0_dense_top3_qdrant` | `dev` | +3.3% [-6.6%, +13.1%] | +0.1189 [+0.0235, +0.2155] | +0.1024 [+0.0239, +0.1851] | -385.3 [-480.5, -290.8] |
| `e2_vi_embedding` | `e1_structural` | `dev` | -3.3% [-11.5%, +4.9%] | -0.0515 [-0.1241, +0.0166] | -0.0347 [-0.0852, +0.0133] | -38.9 [-101.9, +24.0] |
| `e2b_vi_embedding_v2` | `e1_structural` | `dev` | +3.3% [+0.0%, +8.2%] | +0.0599 [+0.0072, +0.1209] | +0.0484 [+0.0055, +0.0959] | -43.3 [-96.7, +11.2] |

- Bộ đánh giá: `golden_v1` (120 câu; `dev` 72, `test` 48, `eval_k = 10`, không cutoff).
- Hiệu số theo cặp: bootstrap 1000 lần trên hiệu số từng câu trong phạm vi (`dev`: 61 câu), lưu bằng `scripts/compare_runs.py --save`.
- Giám khảo generation: `configs/eval/judge_v1.yaml` (`gemini-3.5-flash-lite`, `temp = 0.0`, `faithfulness: claims`).

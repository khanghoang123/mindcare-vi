# Nhật ký kỹ thuật & Cột mốc phát triển (Engineering Log)

## Cột mốc `v0.1.0` — Hạ tầng dữ liệu, Ingestion & Vector Indexing (`B0`)

### Các hạng mục đã xây dựng
- Thiết lập cấu trúc repo, `.gitignore` bảo vệ dữ liệu bản quyền (`data/*`, `*.pdf`, `.env`), môi trường `uv` (`Python 3.12`), `ruff` và `pre-commit`.
- Xây dựng cấu hình trung tâm (`config.py` với `pydantic-settings`), logging chuẩn hóa (`logging_setup.py`), hệ thống ngoại lệ (`exceptions.py`) và lớp kết nối LLM chuẩn OpenAI (`llm/base.py`, `llm/factory.py`) hỗ trợ chuyển đổi linh hoạt giữa Groq và Gemini.
- Xây dựng pipeline làm sạch văn bản DSM-5 tiếng Việt (`loaders.py`, `cleaning.py`, `scripts/clean_data.py`): bỏ trang bìa/watermark, xử lý ngắt dòng giữa câu và chuẩn hóa Unicode `NFC`.
- Xây dựng pipeline tách đoạn baseline `B0` (`TokenTextSplitter(chunk_size=512, chunk_overlap=20)`) kèm cache (`data/cache/b0_token512_cache.json`).
- Tạo vector embedding bằng `BAAI/bge-m3`, lưu `VectorStoreIndex` xuống đĩa kèm `index_meta.json` để kiểm chứng chống lệch model khi nạp lại qua `load_persisted_index()` (tách biệt hoàn toàn khỏi gói `ingestion/`).

### Số liệu đo được
- Nguồn trích xuất: file PDF (`PyMuPDF`), loại bỏ trang bìa watermark đầu tiên (106 trang → **105 trang sạch**)
- Tổng số chunk (`b0_token512`): **269 `TextNode`** (`b0_token512_0001` .. `b0_token512_0269`)
- Mô hình embedding: `BAAI/bge-m3` (**1024 chiều**, lưu tại `data/index_storage/b0_token512/` kèm `index_meta.json`)
- Số lần gọi LLM lúc ingestion (`use_summary_extractor=false`): **0**

### Vấn đề quan sát được (cần cải thiện ở phiên bản tiếp theo)
- `TokenTextSplitter(512, 20)` cắt cứng theo số lượng token nên nhiều đoạn bị cắt ngang danh sách tiêu chuẩn chẩn đoán và mất tiêu đề tên rối loạn ở đầu đoạn.
- Các trang mục lục đầu sách (trang 4–9) cũng bị đưa vào kho index, dễ gây nhiễu khi truy xuất bằng vector.

---

## Cột mốc `v0.1-baseline` — Truy vấn RAG, Agent đa lượt & Đánh giá định lượng (`B0`)

### Các hạng mục đã xây dựng
- Quản lý prompt theo phiên bản dạng file `.md` kèm YAML front matter và kiểm tra khớp biến tự động (`prompts/loader.py`, `qa_answer.v1.md`, `agent_system.v1.md`, `eval_question_gen.v1.md`).
- Xây dựng tầng truy xuất theo giao diện chung `Retriever` Protocol (`retrieval/base.py`, `dense.py`, `citations.py`, `engine.py`): tách biệt bước `aretrieve()` và `asynthesize()` để kiểm soát nhánh từ chối không gọi LLM khi không đủ nguồn, kèm CLI `scripts/ask.py`.
- Xây dựng Agent hội thoại đa lượt (`agent/schemas.py`, `tools.py`, `workflow.py`, `runner.py`) dùng `FunctionAgent` với 2 công cụ `lookup_dsm5` và `save_session_note` (khóa `session_id` và `sources` trong closure để LLM không thể giả mạo định danh hay bịa nguồn), phát luồng `ChatEvent` theo thời gian thực qua `scripts/chat_cli.py`.
- Xây dựng pipeline đánh giá baseline (`evaluation/datasets.py`, `generation_metrics.py`, `report.py`, `scripts/run_eval.py`) chấm 3 chỉ số (`Correctness`, `Faithfulness`, `Relevancy`) bằng model giám khảo tách biệt và xuất `results.csv` + `summary.json`.

### Số đo Baseline `B0`
- **Cấu hình:** `b0_dense_top3` (`BAAI/bge-m3`, dense `top_k=3`, `similarity_cutoff=null`, `response_mode=compact`, prompt `qa_answer.v1`)
- **Model sinh / Model giám khảo:** `openai/gpt-oss-120b` (Groq) / `gemini-3.5-flash-lite` (Gemini)
- **Điểm tương đồng top-1 quan sát trên `ask.py`:**
  - Câu trong phạm vi DSM-5 (trầm cảm chủ yếu): **`0.6860`** (độ trễ `2.48s – 5.63s` trên Gemini)
  - Câu ngoài phạm vi (*Thủ đô của nước Pháp*): **`0.3273`** (chênh ~`0.36` — quan sát bước đầu trên 2 câu mẫu; ngưỡng `similarity_cutoff` chính thức sẽ được chọn trên tập dev có nhãn độc lập ở mốc đánh giá tiếp theo)
- **Đánh giá baseline (`n = 30`, `seed = 42`, `workers = 1`, `--delay 1`):**
  - **Correctness:** **`4.3333 / 5.0`** (25 câu đạt `5.0`, 5 câu `1.0`)
  - **Faithfulness:** **`1.0000 / 1.0`** (30/30 câu `YES`)
  - **Relevancy:** **`0.9667 / 1.0`** (29/30 câu `YES`, 1 câu `NO`)
  - Số câu bị từ chối (`refused`): **`0`**
  - Số câu bị loại vì model chấm trả sai định dạng (`score=None`): **`0`**
- **Độ trễ trả lời (`n = 30`):** **`p50 = 7341.98 ms`**, **`p95 = 12467.06 ms`**, `mean = 6692.93 ms` (tổng thời gian chạy pipeline eval: `676.59s`)
- **Ước lượng chi phí lời gọi API cho 30 câu:** ~30 lượt model sinh + ~120 lượt model giám khảo (30 sinh đề + 90 chấm 3 chỉ số)

### Ghi chú kỹ thuật thực nghiệm về LLM & Agent
- **Gemini 3.x qua cổng OpenAI-compatible:** khi gọi tool trong `FunctionAgent`, `gemini-3.5-flash-lite` yêu cầu trả lại trường đặc thù `thought_signature` ở lượt `tool_result`, dẫn đến lỗi `400 Bad Request` trên `OpenAILike` (còn `gemini-3.8-flash` thường gặp `503 Service Unavailable` ở Free Tier).
- **Groq:** model cũ `llama-3.3-70b-versatile` đã bị ngừng hỗ trợ (`404`); chuyển `configs/llm/groq.yaml` sang **`openai/gpt-oss-120b`** (hỗ trợ chuẩn OpenAI Function Calling, ổn định) và dùng **`gemini-3.5-flash-lite`** làm model giám khảo tách biệt cho Eval.

### Phân tích 5 câu điểm thấp nhất (`1.0 / 5.0`)

| Mã câu | Câu hỏi (tóm tắt ngắn) | Sai ở đâu | Nguyên nhân & hướng khắc phục tiếp theo |
|---|---|---|---|
| `eval_0002` | Hỏi tên rối loạn theo mã mục `16.2.3` | Trả lời nhầm sang rối loạn khác | **Hạn chế của Dense Retriever với mã số chính xác:** trượt chunk mục lục gốc → cần bổ sung **Hybrid Search (BM25 + Dense)**. |
| `eval_0018` | Hỏi phản ứng phân ly nặng nhất trong PTSD | Trả lời nhầm sang triệu chứng phân ly khác (Relevancy `0.0`) | **Retriever lấy trượt đoạn gốc:** kéo 3 chunk lân cận nhưng thiếu đúng chunk chứa đáp án → cần **Structural Chunking** kết hợp **Cross-Encoder Reranker**. |
| `eval_0017` | Hỏi một rối loạn bắt đầu từ trang số mấy | Hệ thống báo không có thông tin | **Nhiễu từ bộ đề tự sinh:** lấy mẫu trúng chunk mục lục đầu sách, tạo câu hỏi không thực tế → cần lọc mục lục và xây **Golden Set** có kiểm duyệt. |
| `eval_0023` | Hỏi độ tuổi khởi phát của "các rối loạn" nhưng không nêu tên bệnh | Trả lời độ tuổi của nhóm rối loạn khác (15 thay vì 5) | **Chunk bị cắt cụt làm mất tên rối loạn:** câu hỏi sinh từ 1 đoạn thiếu ngữ cảnh → cần **Golden Set** và gắn metadata tên rối loạn vào từng chunk. |
| `eval_0003` | Hỏi số lượng tiêu chí chăm sóc không phù hợp | RAG trả lời đúng (3 tiêu chí theo đúng ngữ cảnh), nhưng bị chấm `1.0` | **False Negative từ đáp án mẫu tự sinh:** model sinh đề tạo nhầm đáp án tham chiếu thành 2 tiêu chí → minh chứng rõ cần **Golden Set có người duyệt**. |

### Hạn chế của Baseline & Hướng cải tiến tiếp theo
- Câu hỏi sinh tự động trực tiếp từ 1 chunk dễ trùng từ khóa gốc khiến phân bố điểm phân cực (25 câu `5.0`, 5 câu `1.0`), đồng thời `FaithfulnessEvaluator` nhị phân `YES/NO` mặc định khá hào phóng (`1.0000`) và chưa đo tách biệt chất lượng bộ truy xuất.
- **Ưu tiên tiếp theo:** xây dựng bộ **Golden Set** độc lập có kiểm duyệt kèm độ đo toán học cho bộ truy xuất (`Recall@k`, `MRR`, `Hit Rate`), sau đó thử nghiệm lần lượt **Structural Chunking**, **Hybrid Search (BM25 + Dense)**, **Cross-Encoder Reranker** và tinh chỉnh ngưỡng `similarity_cutoff`.

---

## Chuẩn hóa hạ tầng trước mốc đánh giá Golden Set (`B0` Clean Embedding)

- **Loại bỏ nhiễu metadata khỏi vector embedding (`ingestion/pipeline.py`):** cấu hình `excluded_embed_metadata_keys = ["page", "config", "chunk_id"]` và `excluded_llm_metadata_keys = ["config", "chunk_id"]`, sau đó dựng lại index `b0_token512` (`--rebuild`) trước khi đo truy xuất `B0` trên Golden Set để tách bạch ảnh hưởng với các thử nghiệm chunking về sau. *(Các số đo của mốc `v0.1-baseline` phía trên vẫn giữ nguyên gắn với tag `v0.1-baseline`.)*
- **Củng cố độ ổn định CLI & cấu hình:** nâng `requires-python` lên `>=3.12` (khớp cú pháp PEP 695), chặn phản hồi rỗng thành chuỗi `"None"` trong `RagEngine`, chuyển log JSON sang `sys.stderr`, truyền `HF_TOKEN` trực tiếp vào `HuggingFaceEmbedding` và kiểm tra khớp `index_meta.ingestion_config` khi nạp index.

---

## Cột mốc Đánh giá độc lập — Golden Set `v1` & Baseline `B0`

- **Bộ đánh giá:** `eval/golden/golden_v1.yaml` (120 câu, 45 rối loạn / 17 chương), tách cố định theo rối loạn (`dev = 72`, `test = 48`, `seed = 42`), giám khảo đóng băng trong `configs/eval/judge_v1.yaml` (`faithfulness: claims`, `temp = 0.0`).
- **Kết quả tổng hợp:** xem chi tiết tại [eval/results/ablation.md](../eval/results/ablation.md).
  - `dev` (`61 in / 11 oos`): `Hit@5 = 78.7%`, `MRR@10 = 0.5917`, `EvRec@5 = 69.8%`, `Correctness = 4.16/5`, `Faithfulness (claims) = 89.4%` (đạt 100%: `74.6%`, so với mặc định LlamaIndex `95.1%`), `OOS refusal = 11/11`.
  - `test` (`41 in / 7 oos`): `Hit@5 = 75.6%`, `MRR@10 = 0.5853`, `EvRec@5 = 64.0%`, `Correctness = 4.54/5`, `Faithfulness (claims) = 87.2%` (đạt 100%: `73.2%`), `OOS refusal = 7/7`.
  - Ma trận quy lỗi trên `dev`: `41` đúng có nguồn | `3` LLM sai dù có nguồn | `4` đúng nhờ kiến thức ngoài | **`13` truy xuất trượt** (`13/16` câu sai là do truy xuất).

### Các vấn đề chính rút ra trên tập `dev`
- **`lay_symptom` yếu nhất (`Hit@5 = 65.4%`):** dense thuần dễ kéo nhầm theo từ khóa bề mặt (ví dụ `g068` OCD kiểm tra trước khi ngủ bị kéo sang chunk rối loạn giấc ngủ) → cần thêm Hybrid Search + Reranker.
- **Mất ngữ cảnh rối loạn & nhiễu mục lục:** `g001` (MDD) tụt hạng 8 do bị các chunk trầm cảm trong chương Lưỡng cực đè lên; các chunk mục lục (`0005`–`0015`) vẫn lọt top-5 và `TokenTextSplitter(512)` cắt rời tiêu chuẩn (`EvRec@5 = 69.8%`) → cần lọc mục lục và chuyển sang Structural Chunking.
- **Ngưỡng cắt OOS:** `off_domain` tách rõ (`top1` trung vị `0.36` vs `in_scope` `0.67`), nhưng `near_domain` có ca trùng tên bệnh đạt `0.67` (`g115`) → cần kết hợp `similarity_cutoff` (~`0.45–0.50`) với prompt siết phạm vi (`qa_answer.v2`).
- **Ghi chú dữ liệu:** bản dịch PDF gốc bị thiếu từ "không" ở tiêu chuẩn G của DMDD trang 35 (đã đổi `g030` sang hỏi tiêu chuẩn H khởi phát trước 10 tuổi); câu trả lời quá dài ở `g009` chạm trần `1024` token làm JSON chấm bị cắt cụt ở lần chạy đầu (đã chấm bù qua `--resume`).

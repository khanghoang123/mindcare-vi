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

---

## Chuyển kho vector sang Qdrant (`B0` trên Qdrant)

- **Hạ tầng:** Qdrant `v1.20.3` chạy bằng Docker Compose (`make qdrant-up`), cổng chỉ mở cho `127.0.0.1`; kết nối qua `qdrant-client 1.20.0` và `llama-index-vector-stores-qdrant 0.11.0`. Mỗi cấu hình index là một collection riêng (ví dụ `dsm5_e1_structural__bge_m3`).
- **Mã điểm:** Qdrant chỉ nhận UUID hoặc số nguyên nên id của điểm là `uuid5(chunk_id)`; `chunk_id` vẫn nằm trong payload, nhờ vậy báo cáo và đánh giá giữ nguyên mã chunk.
- **Chống lệch dữ liệu:** `index_meta.json` lưu `processed_sha256` của file chunk. Nếu file chunk đổi mà collection chưa dựng lại, `build_index.py` và `run_eval.py` đều dừng và yêu cầu `--rebuild`.
- **Kiểm tra chuyển kho:** dựng lại `B0` trên Qdrant, danh sách top-10 trùng bản lưu đĩa ở **`72/72`** câu dev, các chỉ số giữ nguyên (`Hit@5 = 78.7%`, `MRR@10 = 0.5917`, `nDCG@10 = 0.6147`). Collection chỉ vài trăm vector, dưới ngưỡng dựng chỉ mục HNSW, nên Qdrant quét toàn bộ và cho kết quả như tìm kiếm chính xác.
- **Độ trễ:** với `QDRANT_URL=localhost`, p50 truy xuất lên `470 ms` vì trên Windows `localhost` thử IPv6 (`::1`) trước, mỗi kết nối mới chậm thêm khoảng `0.2 s`; đổi sang `http://127.0.0.1:6333` còn `194 ms` (bản lưu đĩa: `231 ms`).

---

## Cột mốc Thử nghiệm `E1` — Chunking theo cấu trúc tài liệu DSM-5

### Các hạng mục đã xây dựng
- **Parser cấu trúc (`ingestion/structure_parser.py`):** tách văn bản sạch thành 17 chương → 92 rối loạn (`1.1`–`1.92`) → mục con (`1.N.M`) → 338 khối theo loại mục (`criteria` 133, `differential` 85, `coding` 77, `notes` 21, `specifiers` 20, `other` 2). Tiêu đề rối loạn và mục con nhận diện qua số thứ tự; tiêu đề chương qua dòng viết hoa, kiểm tra bằng `str.isupper()` vì trong Unicode chữ hoa và chữ thường tiếng Việt nằm xen kẽ, khoảng ký tự `[A-ZÀ-Ỹ]` bắt nhầm cả chữ thường; loại mục qua từ mở đầu dòng (`Mã số`, `A.`, `Chẩn đoán phân biệt`, `Biệt định`, `Lưu ý`). Bỏ 7 trang mục lục (tr. 4–10); số tiêu đề rối loạn khớp số mục trong mục lục (`92/92`).
- **Chunker (`ingestion/chunkers.py`):** mỗi chunk là một khối hoặc một phần khối, mở đầu bằng dòng `<rối loạn> – <tên mục>`. Khối dài hơn 512 token được cắt theo ranh giới tiêu chuẩn (`A.`, `B.`…), sau đó theo mục con (`1.`, `a.`…), cắt theo câu là phương án cuối; phần sau lặp lại dòng mở đầu của tiêu chuẩn để không mất ngữ cảnh. Khối có nội dung dưới 64 token (chủ yếu dòng `Mã số`) được gộp vào khối kề của cùng rối loạn trước khi cắt. Chunker chỉ chia và ghép dòng gốc, không sửa chữ; metadata (`disorder`, `section_type`, `page`…) không đưa vào embedding.
- **Kiểm tra chất lượng chunk:** `check_golden.py --config` xác nhận mọi trích dẫn golden nằm trọn trong một chunk; `--check-metadata` so `disorder` và `section_type` của chunk chứa trích dẫn với nhãn golden. `compare_runs.py` so hai lần chạy theo cặp và in chi tiết các câu đổi kết quả (`--details`).

### Số liệu chunk
- `368` chunk, trung vị `312.5` token (p90 `485`, tối đa `511`); `B0` có `269` chunk, trung vị `504`. Tổng số token nhỉnh hơn 4% (`114491` so với `109649`) do mỗi chunk thêm một dòng tiêu đề.
- Trích dẫn golden nằm trọn trong chunk: `268/269`. Riêng `g005` (test) bị cắt vì trích dẫn vắt qua ranh giới giữa hai mục (dòng ghi chú và dòng `A.` của bộ tiêu chuẩn kế tiếp).
- Metadata khớp nhãn golden: dev `160/160` cả rối loạn lẫn loại mục; toàn bộ golden: rối loạn `268/268`, loại mục `266/268` (`g042`: khối "Biệt định" dưới 64 token đã gộp vào chunk tiêu chuẩn đứng trước).
- `max_tokens = 512` (bằng `chunk_size` của `B0`) và `min_tokens = 64` giữ cố định, không dò tham số trên dev.

### Kết quả trên tập `dev` (61 câu trong phạm vi)

| Chỉ số | `B0` | `E1` | Δ (CI 95% theo cặp) |
|---|---:|---:|---|
| Hit@1 | 44.3% | 63.9% | **+19.7%** [+6.6%, +34.4%] |
| Hit@3 | 72.1% | 73.8% | +1.6% [-9.8%, +13.1%] |
| Hit@5 | 78.7% | 82.0% | +3.3% [-6.6%, +13.1%] |
| Hit@10 | 86.9% | 86.9% | +0.0% [-6.6%, +6.6%] |
| MRR@10 | 0.5917 | 0.7107 | **+0.1189** [+0.0235, +0.2155] |
| nDCG@10 | 0.6147 | 0.7171 | **+0.1024** [+0.0239, +0.1851] |
| EvRecall@5 | 69.8% | 75.4% | +5.6% [-3.4%, +15.6%] |
| Token@5 | 2280.1 | 1894.8 | **-385.3** [-480.5, -290.8] |

- **Cách so sánh:** đối chứng là `B0` dựng trên cùng kho Qdrant, nên chênh lệch chỉ đến từ cách chunk. Dev chỉ có 61 câu trong phạm vi (CI 95% của Hit@5 tính riêng đã rộng ~21 điểm), nên dùng bootstrap theo cặp (1000 lần) trên hiệu số từng câu thay vì so hai khoảng tin cậy riêng lẻ. Tiêu chí chốt trước khi chạy: giữ cấu hình mới khi CI của ΔHit@5 hoặc ΔMRR@10 nằm hẳn trên 0 và chỉ số còn lại không giảm; nếu chưa phân định được thì chọn cấu hình tốn ít token ngữ cảnh hơn.
- **Kết luận: giữ `E1`** làm cách chunk cho các thử nghiệm tiếp theo. ΔMRR@10 và ΔnDCG@10 có CI nằm hẳn trên 0: chunk đúng lên đầu danh sách thường xuyên hơn (Hit@1 `+19.7` điểm) trong khi ngữ cảnh top-5 ngắn hơn 17%, nên cải thiện không đến từ chunk dài hơn. Hit@5 tăng `+3.3` điểm nhưng chưa có ý nghĩa thống kê trên 61 câu.
- **Kiểm tra độ chắc của kết quả:**
  - Dòng tiêu chuẩn lặp lại: do phần sau của một tiêu chuẩn dài lặp lại dòng mở đầu, các câu `g001`, `g003`, `g032`, `g038` có 2–4 chunk chứa trích dẫn (ở `B0` mỗi trích dẫn chỉ nằm trong 1 chunk). Nếu không tính các dòng lặp khi xác định chunk liên quan, `g001` tụt từ hạng 1 xuống 9, `g003` từ 1 xuống 2; ΔMRR@10 còn `+0.096` [-0.001, +0.191], ΔHit@1 còn `+16.4` điểm [+1.6, +29.5]. Kết luận giữ `E1` không đổi vì token ngữ cảnh vẫn thấp hơn rõ, nhưng mức tăng MRR thực chất nhỏ hơn con số ở bảng.
  - Bỏ mục lục: không phải nguồn chênh lệch. Chunk mục lục của `B0` chiếm 7/305 vị trí top-5 và chưa lần nào đứng trên chunk đúng; loại chúng khỏi kết quả `B0` không làm đổi Hit@5 hay MRR.
  - Độ trễ: p50 truy xuất `194 → 255 ms`, nhưng tổng thời gian chạy 72 câu gần bằng nhau (`25.6 s` và `25.1 s`) và câu truy vấn đi qua cùng model embedding, nên nhiều khả năng đây là dao động của máy giữa hai lần chạy.

### Phân tích các câu đổi kết quả
- **`lookup` `81.8% → 100%` (4 câu đạt, không câu nào mất):** `g001` (trầm cảm chủ yếu), `g021` (phổ tự kỉ), `g038` (stress cấp), `g041` (triệu chứng cơ thể) có chunk đúng từ hạng 7–8 hoặc ngoài top-10 lên hạng 1. Câu tra cứu nêu tên rối loạn nên khớp với dòng tiêu đề đầu chunk, và khối tiêu chuẩn không còn bị cắt theo số token; riêng `g001` lên hạng 1 nhờ dòng tiêu chuẩn A được lặp lại ở phần sau của khối.
- **`lay_symptom` `65.4% → 61.5%` (mất `g011`, `g062`, `g085`; đạt `g058`, `g060`):** câu kể triệu chứng không nêu tên bệnh nên dòng tiêu đề không giúp được, và chunk đứng đầu thường là rối loạn lân cận: ám ảnh – cưỡng bức bị kéo sang tích trữ / nhổ tóc (`g011`), lo âu chia tách sang nhóm rối loạn giấc ngủ (`g062`), nhân cách ranh giới sang nhân cách né tránh (`g085`). Ở `g011` và `g062`, chunk đúng chứa nhiều âm tiết của câu hỏi hơn chunk top-1 (`32%` so với `21%`, `33%` so với `23%`) → tín hiệu từ khóa (BM25) có thể bù cho dense ở nhóm câu này. Hai câu đạt: `g058` (rối loạn điều chỉnh khí sắc, hạng 9 → 4) và `g060` (trầm cảm dai dẳng, hạng 7 → 1).
- **`differential` `100% → 92.3%` (mất `g098`):** khối "Chẩn đoán phân biệt" của rối loạn triệu chứng cơ thể và rối loạn lo âu có bệnh đứng hạng 1–2, còn trích dẫn nằm trong khối tiêu chuẩn (hạng 10 và ngoài top-10). Câu hỏi dạng so sánh khớp với dòng tiêu đề "Chẩn đoán phân biệt" của hai khối này, dù chunk đúng chứa tới `82%` âm tiết của câu hỏi (top-1: `50%`).

### Hạn chế & hướng cải tiến tiếp theo
- `lay_symptom` vẫn là nhóm yếu nhất (`61.5%`) và E1 không cải thiện được → thử Hybrid Search (BM25 + dense) và Cross-Encoder Reranker trên chunk E1, cân nhắc viết lại câu hỏi đời thường sang thuật ngữ chuyên môn trước khi truy xuất.
- So sánh embedding `AITeamVN/Vietnamese_Embedding` với `BAAI/bge-m3` trên cùng bộ chunk E1 (`E2`).
- Phân tách câu ngoài phạm vi gần như không đổi: trung vị điểm top-1 trong phạm vi `0.674`, `near_domain` `0.562`, `off_domain` `0.368` (`B0`: `0.674`, `0.546`, `0.362`) → ngưỡng `similarity_cutoff` vẫn cần chọn cùng prompt siết phạm vi.

---

## Cột mốc Thử nghiệm `E2` — Embedding tiếng Việt trên chunk `E1`

### Thiết lập
- **So sánh:** `BAAI/bge-m3` với `AITeamVN/Vietnamese_Embedding` (Apache 2.0), model fine-tune từ `bge-m3` trên khoảng 300 nghìn bộ ba câu hỏi – tài liệu tiếng Việt, cùng 1024 chiều và CLS pooling. Cấu hình `e2_vi_embedding` chỉ khác `e1_structural` ở `embedding_model` và collection (`dsm5_e1_structural__vi_emb`), dùng chung 368 chunk `E1`.
- **Đầu vào:** câu thô, không tách từ, không thêm tiền tố truy vấn (đúng cách dùng trong model card); chunk dài tối đa 512 token, ngắn hơn nhiều so với độ dài 2048 token lúc huấn luyện model.
- **Chống nhầm model:** hai model cùng ra vector 1024 chiều nên Qdrant không báo lỗi kích thước khi truy vấn nhầm collection. `index_meta.json` ghi tên model và `load_index()` từ chối nạp khi lệch; đã thử nạp collection `E1` bằng `Vietnamese_Embedding`, lệnh bị chặn trước khi gọi tới Qdrant.
- **Tiêu chí chốt trước khi chạy:** giữ `Vietnamese_Embedding` khi CI 95% theo cặp của ΔHit@5 hoặc ΔMRR@10 nằm hẳn trên 0 và chỉ số còn lại không giảm. Nếu chưa phân định được thì giữ `bge-m3`, vì repo `bge-m3` có sẵn trọng số sparse (`sparse_linear.pt`) dùng được cho hybrid search về sau, còn `Vietnamese_Embedding` không có; giữ một model cũng tránh phải nạp thêm model thứ hai (~2.3 GB RAM).
- **Số liệu tham khảo từ model card:** trên Legal Zalo 2021, Accuracy@1 `0.727` so với `0.568` của `bge-m3`. Đó là miền văn bản pháp luật, nên mức chênh này chưa chắc lặp lại trên DSM-5.
- **Ứng viên thứ hai:** sau khi `Vietnamese_Embedding` không vượt `bge-m3`, thử thêm `AITeamVN/Vietnamese_Embedding_v2` (cùng tác giả và kiến trúc, huấn luyện trên khoảng 1.1 triệu bộ ba) với cùng tiêu chí. Như vậy có 2 model được so với `bge-m3` trên cùng tập dev.

### Kết quả trên tập `dev` (61 câu trong phạm vi, cùng 368 chunk `E1`)

| Chỉ số | `bge-m3` | `Vietnamese_Embedding` | Δ (CI 95% theo cặp) | `Vietnamese_Embedding_v2` | Δ (CI 95% theo cặp) |
|---|---:|---:|---|---:|---|
| Hit@1 | 63.9% | 55.7% | -8.2% [-19.7%, +3.3%] | 70.5% | +6.6% [-3.3%, +16.4%] |
| Hit@3 | 73.8% | 73.8% | +0.0% [-8.2%, +8.2%] | 80.3% | **+6.6%** [+1.6%, +13.1%] |
| Hit@5 | 82.0% | 78.7% | -3.3% [-11.5%, +4.9%] | 85.2% | +3.3% [+0.0%, +8.2%] |
| Hit@10 | 86.9% | 86.9% | +0.0% [-6.6%, +6.6%] | 90.2% | +3.3% [-3.3%, +9.8%] |
| MRR@10 | 0.7107 | 0.6592 | -0.0515 [-0.1241, +0.0166] | 0.7706 | **+0.0599** [+0.0072, +0.1209] |
| nDCG@10 | 0.7171 | 0.6824 | -0.0347 [-0.0852, +0.0133] | 0.7655 | **+0.0484** [+0.0055, +0.0959] |
| EvRecall@5 | 75.4% | 73.8% | -1.6% [-7.9%, +4.1%] | 80.3% | **+4.9%** [+1.4%, +9.3%] |
| Token@5 | 1894.8 | 1855.8 | -38.9 [-101.9, +24.0] | 1851.4 | -43.3 [-96.7, +11.2] |

- **Kết luận: chọn `Vietnamese_Embedding_v2`** cho các thử nghiệm tiếp theo. ΔMRR@10 có CI nằm hẳn trên 0 và Hit@5 không giảm (không câu nào mất Hit@5, thêm 2 câu đạt), đúng tiêu chí đã chốt. `Vietnamese_Embedding` không đạt: mọi chỉ số đều thấp hơn hoặc bằng `bge-m3`, dù chưa có ý nghĩa thống kê.
- **Mức độ chắc chắn:**
  - Đã so 2 model với `bge-m3` trên cùng tập dev. Nếu hiệu chỉnh cho 2 lần so sánh (CI 97.5%, bootstrap 10000 lần), ΔMRR@10 của v2 là `+0.060` [-0.003, +0.129], tức chạm 0; cận dưới của CI 95% cũng dao động quanh 0 khi đổi seed (2/20 seed cho giá trị âm). Bằng chứng ở mức vừa đủ, cần xác nhận lại trên tập test.
  - Các chỉ số cùng chiều: Hit@3, nDCG@10 và EvRecall@5 đều có CI nằm trên 0; ở nhóm `lay_symptom` có 11 câu lên hạng, 3 câu xuống hạng.
  - Không tính dòng tiêu chuẩn lặp lại khi xác định chunk liên quan, ΔMRR@10 vẫn là `+0.070` [+0.013, +0.131].
- **Chi phí:** cùng kích thước với `bge-m3` (2.3 GB trọng số, 1024 chiều); dựng collection mất `225 s` cho 368 chunk trên CPU.

### Phân tích
- **v2 lấy lại hai câu `lay_symptom` mà E1 từng làm mất:** `g011` (ám ảnh – cưỡng bức, hạng 6 → 2) và `g062` (lo âu chia tách, ngoài top-10 → 4). Nhiều câu lời kể khác lên hạng 1: `g064` (lo âu xã hội, 4 → 1), `g077` (chán ăn tâm lý, 2 → 1), `g078` (ăn nhiều tâm lý, 2 → 1), `g083` (bùng nổ từng cơn, 2 → 1).
- **v1 làm `lay_symptom` tệ đi** (`61.5% → 53.8%`, mất `g007`, `g010`, `g058`, `g060`) và có lúc xếp chunk lạc đề lên đầu (`g007` kể triệu chứng trầm cảm nhưng top-1 là tâm thần phân liệt). Hai phiên bản cùng tác giả, cùng kiến trúc nhưng khác lượng dữ liệu huấn luyện (300 nghìn so với 1.1 triệu bộ ba) lại cho kết quả ngược chiều → dữ liệu fine-tune quyết định nhiều hơn việc model được gắn nhãn "tiếng Việt".
- **Chunk "hút" truy vấn ở v2:** chunk tiêu chuẩn của `Ỉa đùn` lọt top-3 ở 5/26 câu lời kể và `Đái dầm` ở 2/26 (ví dụ `g011`, `g062`, `g078`, `g083`), dù không liên quan; với `bge-m3` con số này là 0 → cần reranker để đẩy chúng xuống.
- **Tách câu ngoài phạm vi:** model tiếng Việt cho câu ngoài phạm vi điểm top-1 thấp hơn rõ. Chênh trung vị giữa câu trong phạm vi và `near_domain`: `0.268` (v2), `0.198` (v1), `0.112` (`bge-m3`). Với ngưỡng vừa đủ loại cả 8 câu `near_domain`, số câu trong phạm vi bị loại nhầm là 14/61 (v2), 9/61 (v1) và 32/61 (`bge-m3`). Chỉ có 11 câu ngoài phạm vi nên đây mới là quan sát; `similarity_cutoff` phải chọn lại theo thang điểm của v2 (trung vị điểm top-1 trong phạm vi `0.548`, `bge-m3` là `0.674`).
- **Model card và DSM-5:** trên Legal Zalo 2021 hai phiên bản gần như ngang nhau (Accuracy@1 `0.727` và `0.726`), nhưng trên DSM-5 v1 kém `bge-m3` còn v2 hơn `bge-m3` → số liệu công bố ở một miền không dự đoán được kết quả ở miền khác.

### Hạn chế & hướng cải tiến tiếp theo
- v2 không có trọng số sparse như `bge-m3`, nên Hybrid Search sẽ ghép dense v2 với BM25.
- Thử reranker (ví dụ `AITeamVN/Vietnamese_Reranker` hoặc một cross-encoder đa ngữ) để xử lý các chunk "hút" truy vấn và các câu `lay_symptom` còn trượt.
- Xác nhận lựa chọn v2 trên tập test cùng với các thay đổi truy xuất khác.

---

## Trích nguồn theo cấu trúc & quyết định về `SummaryExtractor`

- **Trích nguồn có tên rối loạn và tên mục:** `format_citation()` dùng tên rối loạn (hoặc tên mục con nếu chunk thuộc mục con), tên mục tiếng Việt và trang của chính các dòng trong chunk, ví dụ `Rối loạn trầm cảm chủ yếu, Tiêu chuẩn chẩn đoán, tr. 36` hay `Rối loạn Tourette, Tiêu chuẩn chẩn đoán, tr. 19`. Tên tiếng Anh trong ngoặc ở cuối được bỏ, còn phần ngoặc tiếng Việt giữ nguyên (`Rối loạn lo âu xã hội (ám ảnh sợ xã hội)`); đã chạy qua cả 147 tên rối loạn và mục con. Chunk cắt theo token không có metadata rối loạn vẫn hiển thị dạng cũ `DSM-5, tr. 36 (b0_token512_0087)`.
- **Bảng tên mục dùng chung:** `SectionType` và `SECTION_TITLES` chuyển sang `mindcare/sections.py`, để parser, trích nguồn và golden set dùng chung một bảng; `citations.py` không phải import trực tiếp từ gói `ingestion`. Tách lại toàn bộ chunk E1 sau khi chuyển cho kết quả giống hệt file cũ (`368/368`), nên không phải dựng lại collection nào.
- **`SummaryExtractor`: không dùng.** Dòng tiêu đề đầu mỗi chunk E1 đã mang đúng ngữ cảnh mà bản tóm tắt định bổ sung (tên rối loạn, tên mục). Bật extractor tốn một lời gọi LLM cho mỗi chunk (368 lời gọi với E1), và `IngestionCache` chỉ lưu khi cả bước chạy xong nên một lỗi 429 giữa chừng làm mất toàn bộ lượt gọi. Ingestion vẫn giữ 0 lời gọi LLM.
- **Cấu hình mặc định:** `DEFAULT_RETRIEVAL_CONFIG` mà `ask.py` và `chat_cli.py` dùng khi không truyền `--config` vẫn là `b0_dense_top3` (index lưu đĩa, chạy được khi chưa bật Docker); chỉ chuyển sang cấu hình mới khi đã có số generation của cấu hình cuối.

---

## Cột mốc Thử nghiệm `E3` — Hybrid search (dense + BM25 tiếng Việt)

### Thiết lập
- **So sánh:** `e2b_vi_embedding_v2` (dense) với hybrid dense v2 + BM25, trộn bằng Reciprocal Rank Fusion (`k = 60`, mỗi nhánh 30 ứng viên). BM25 thử hai cách tách token: theo âm tiết, và theo từ bằng `underthesea` (`rối_loạn`, `ám_ảnh`, `cưỡng_bức`).
- **BM25 chạy trong RAM (`bm25s`):** chỉ mục dựng lúc khởi động từ chính file chunk của collection (đối chiếu `processed_sha256`), gồm cả dòng tiêu đề `<rối loạn> – <tên mục>`; với 368 chunk mất `0.07 s` (âm tiết) hoặc `2.4 s` (theo từ). Chế độ `mode: bm25` chạy độc lập, không cần Qdrant hay model embedding.
- **Phương án không dùng:** `BM25Retriever` của LlamaIndex mặc định dùng stemmer và stopword tiếng Anh, bỏ mọi token 1 ký tự (`ý`, `ở`), và tham số tách token tùy chỉnh đã bị đánh dấu bỏ. Sparse của BGE-M3 không dùng được với embedding v2 (v2 không có trọng số sparse); chạy thêm `bge-m3` chỉ để lấy sparse tốn thêm 2.3 GB RAM và một lượt encode mỗi câu hỏi trên CPU.
- **Tiêu chí chốt trước khi chạy:** giữ hybrid khi CI 95% theo cặp của ΔHit@5 hoặc ΔMRR@10 nằm hẳn trên 0 và chỉ số còn lại không giảm; nếu không phân định được thì giữ dense (ít thành phần hơn). Nếu cả hai cách tách cùng đạt thì chọn tách âm tiết (không thêm thư viện), trừ khi so cặp trực tiếp cho thấy tách theo từ hơn rõ (CI của ΔMRR@10 nằm hẳn trên 0).
- **Chốt trước cho các thử nghiệm sau trong tuần:**
  - Reranker: cùng tiêu chí chất lượng, cộng ngân sách độ trễ: p50 của bước rerank ≤ `3 s` mỗi câu trên CPU. Reranker đạt chất lượng nhưng vượt ngân sách vẫn được giữ để đo chất lượng, còn khi chat trên CPU thì tắt mặc định.
  - Viết lại truy vấn bằng LLM: chỉ thử khi Hit@5 của `lay_symptom` sau reranker vẫn là nhóm thấp nhất và dưới 80%.
  - `similarity_cutoff`: chỉ bật khi trên dev không từ chối nhầm câu trong phạm vi nào (`0/61`); ngưỡng so trên cosine của nhánh dense, không so trên điểm đã trộn.
  - `rrf_k`, số ứng viên và tham số BM25 (`k1 = 1.5`, `b = 0.75`) giữ mặc định, không dò trên dev.

### Kết quả trên tập `dev` (61 câu trong phạm vi, cùng 368 chunk `E1`)

| Chỉ số | `e2b` (dense) | Hybrid âm tiết | Δ (CI 95% theo cặp) | Hybrid theo từ | Δ (CI 95% theo cặp) |
|---|---:|---:|---|---:|---|
| Hit@1 | 70.5% | 67.2% | -3.3% [-14.8%, +8.2%] | 67.2% | -3.3% [-14.8%, +8.2%] |
| Hit@3 | 80.3% | 85.2% | +4.9% [-4.9%, +14.8%] | 82.0% | +1.6% [-6.6%, +9.8%] |
| Hit@5 | 85.2% | 86.9% | +1.6% [-6.6%, +9.8%] | 83.6% | -1.6% [-9.8%, +4.9%] |
| Hit@10 | 90.2% | 93.4% | +3.3% [-3.3%, +9.8%] | 90.2% | +0.0% [-6.6%, +6.6%] |
| MRR@10 | 0.7706 | 0.7673 | -0.0032 [-0.0859, +0.0747] | 0.7531 | -0.0175 [-0.0875, +0.0587] |
| nDCG@10 | 0.7655 | 0.7411 | -0.0243 [-0.0914, +0.0394] | 0.7309 | -0.0346 [-0.0936, +0.0251] |
| EvRecall@5 | 80.3% | 79.2% | -1.1% [-7.9%, +6.6%] | 76.0% | -4.4% [-11.2%, +1.9%] |
| Token@5 | 1851.4 | 1973.4 | **+122.0** [+62.5, +186.3] | 1930.1 | **+78.6** [+11.0, +148.3] |
| Hit@5 `lookup` (22 câu) | 100% | 90.9% | -9.1% [-22.7%, +0.0%] | 95.5% | -4.5% [-13.6%, +0.0%] |
| Hit@5 `lay_symptom` (26 câu) | 69.2% | 76.9% | +7.7% [-3.9%, +23.1%] | 65.4% | -3.9% [-19.2%, +11.5%] |
| Hit@5 `differential` (13 câu) | 92.3% | 100% | +7.7% [+0.0%, +23.1%] | 100% | +7.7% [+0.0%, +23.1%] |

- **BM25 chạy riêng** (cùng 61 câu): Hit@5 `73.8%` (âm tiết) và `75.4%` (theo từ), MRR@10 `0.600` và `0.521`, đều thấp hơn dense; Token@5 `2051.9` và `1971.7`, dài hơn dense.
- **Kết luận: giữ dense `e2b_vi_embedding_v2`, không dùng hybrid.** Với cả hai cách tách, CI của ΔHit@5 và ΔMRR@10 đều chứa 0, nên theo tiêu chí đã chốt giữ cấu hình ít thành phần hơn. Hybrid không làm tổng thể tốt lên hay kém đi mà đổi chất lượng giữa các nhóm câu: với tách âm tiết, MRR@10 của `lay_symptom` tăng `0.544 → 0.675`, còn của `lookup` giảm `0.977 → 0.837`. Ngữ cảnh top-5 dài thêm `122` token (CI nằm hẳn trên 0) do hybrid đưa vào các chunk mà BM25 chọn. Độ trễ gần như không đổi (p50 `191 → 200 ms`; nhánh BM25 tốn `0.3–2 ms` mỗi câu).
- **Kiểm tra cài đặt:** điểm RRF tính lại từ hạng của từng nhánh khớp với điểm top-1 trong báo cáo ở cả 139 lượt tính được chính xác, và không có cặp chunk nào trong top-10 bị xếp ngược thứ tự → kết quả không đến từ lỗi khi trộn.
- **Số lần thử trên dev:** 2 cấu hình hybrid (cộng 2 lần chạy BM25 riêng để đọc lỗi).

### Phân tích các câu đổi kết quả
- **`lay_symptom`: 9 câu lên hạng, 3 câu xuống hạng (tách âm tiết).** Ba câu mà phân tích `E1` cho rằng từ khóa có thể giúp đều lên hạng: `g011` (2 → 1), `g062` (4 → 1), `g098` (`differential`, 9 → 2). Thêm Hit@5 ở `g068` (ám ảnh – cưỡng bức, ngoài top-10 → 2), `g072` (stress cấp, 7 → 2) và `g073` (rối loạn thích ứng, 6 → 1). Chunk "hút" truy vấn bị đẩy khỏi top-3: `Ỉa đùn` còn ở 1/26 câu lời kể (dense: 5/26), `Đái dầm` 0/26 (dense: 2/26).
- **`lookup`: 5/22 câu xuống hạng, mất Hit@5 ở `g001` (trầm cảm chủ yếu, 1 → 6) và `g043` (chán ăn tâm lý, 1 → 6).** Khi tách âm tiết, BM25 không nhận ra tên rối loạn: âm tiết `loạn` có trong 359/368 chunk, `thần` trong 158 chunk. Ở `g024` (rối loạn loạn thần ngắn), top-5 BM25 là chunk tiêu chuẩn của 5 rối loạn khác có chứa `kéo dài`, `tối thiểu`, `thời gian` như câu hỏi, còn chunk đúng không chứa từ nào trong ba từ này. Ở `g043`, 4/5 chunk top-5 BM25 thuộc các rối loạn ăn uống khác có nhắc tên "chán ăn tâm lý".
- **Cơ chế của RRF:** chunk có trong cả hai danh sách 30 ứng viên (điểm ≥ `2/90 ≈ 0.022`) luôn đứng trên chunk chỉ có ở một danh sách (tối đa `1/61 ≈ 0.016`). Chunk đúng hạng 1 bên dense của `g001` không có trong 30 ứng viên BM25 nên rơi khỏi top-10. `g007` (lời kể trầm cảm, hạng 3 → ngoài top-10) cũng vậy: lời kể "chán nản, chẳng còn muốn làm chuyện gì mình từng thích" gần như không trùng chữ với văn bản tiêu chuẩn (chunk đúng chỉ chứa `19%` âm tiết của câu hỏi), nên BM25 không đưa chunk đúng vào 30 ứng viên.
- **Tách theo từ so với tách âm tiết** (so cặp trực tiếp: ΔMRR@10 `-0.0143` [-0.0783, +0.0427]): tách từ giúp `lookup` (Hit@5 `95.5%` so với `90.9%`) vì tên rối loạn thành từ ghép ít gặp hơn (`loạn_thần` có trong 55/368 chunk; chunk đúng của `g024` ở hạng 4 trong BM25, so với hạng 24 khi tách âm tiết), nhưng làm hại `lay_symptom` (`65.4%` so với `76.9%`, mất `g068`, `g073`, `g075`). Tách từ làm mất các khớp ở mức âm tiết (ở `g073`, câu hỏi và chunk đúng chung 14 âm tiết nhưng chỉ 8 từ, chủ yếu `sau`, `khi`, `tháng`, `không`), và `underthesea` tách sai một số lời kể đời thường (`yên_dù` ở `g075`, `van_bếp` ở `g068`).

### Hạn chế & hướng cải tiến tiếp theo
- **Nguồn ứng viên cho reranker:** hybrid không xếp hạng tốt hơn nhưng phủ rộng hơn: chunk đúng nằm trong top-10 ở 57/61 câu (dense: 55/61); trong 6 câu dense không có chunk đúng ở top-10, BM25 tìm thấy chunk đúng trong 30 ứng viên ở 4 câu (`g051`, `g057`, `g068`, `g085`). Reranker chấm lại từng cặp câu hỏi – chunk, không dựa vào sự đồng thuận giữa hai nhánh, nên cần đo độ phủ ứng viên của dense và của hợp hai nhánh trước khi chọn nguồn ứng viên.
- Chunk "hút" truy vấn vẫn còn ở dense (`Ỉa đùn` trong top-3 ở 5/26 câu lời kể) → kiểm tra lại sau reranker.
- **BM25 tiếng Việt:** tách âm tiết mất nghĩa của từ ghép, tách từ lại sai ở lời kể đời thường. Nếu dùng lại BM25, có thể thử tách âm tiết kèm cặp âm tiết liền nhau (`loạn thần` thành một token) để không cần bộ tách từ.

---

## Cột mốc Thử nghiệm `E4` — Reranker (cross-encoder)

### Thiết lập
- **So sánh:** `e2b_vi_embedding_v2` với cùng bộ truy xuất cộng một cross-encoder chấm lại N ứng viên đầu, chạy trên CPU bằng `CrossEncoder` của `sentence-transformers`: `BAAI/bge-reranker-v2-m3` (568M tham số, đa ngữ) và `AITeamVN/Vietnamese_Reranker` (fine-tune từ `bge-reranker-v2-m3` trên khoảng 1.1 triệu bộ ba tiếng Việt, cùng tác giả với embedding v2).
- **Đầu vào của reranker:** cặp (câu hỏi, toàn văn chunk gồm dòng tiêu đề `<rối loạn> – <tên mục>`), `max_length = 512`. Theo tokenizer XLM-R, chunk E1 dài tối đa 317 token và câu hỏi tối đa 64 token, nên không cặp nào bị cắt.
- **Nguồn và số ứng viên, chốt trước khi chạy reranker:** reranker chỉ đổi thứ tự trong N ứng viên, nên không cứu được câu có chunk đúng nằm ngoài N. Trước tiên đo trên dev số câu có chunk đúng trong 10, 20, 30 ứng viên đầu của dense (`e2b`) và của hybrid âm tiết (`e3a`), không chạy reranker và không ghi vào bảng ablation (`--eval-k 30 --no-save`). Chọn phương án rẻ nhất trong các phương án phủ kém phương án tốt nhất không quá 1 câu, theo thứ tự: dense 10, hybrid 10, dense 20, hybrid 20, dense 30, hybrid 30.
- **Tiêu chí:** như E3, cùng mốc `e2b`. Nếu cả hai reranker cùng đạt thì chỉ chọn bản tốt hơn khi so cặp trực tiếp hai bản cho CI của ΔMRR@10 nằm hẳn một phía của 0; nếu không thì chọn bản có p50 thấp hơn, vẫn ngang thì chọn `bge-reranker-v2-m3` (model gốc, không phụ thuộc một bộ dữ liệu fine-tune).
- **Tokenizer:** `Vietnamese_Reranker` chỉ có tokenizer dạng SentencePiece (`sentencepiece.bpe.model`, không có `tokenizer.json`), nên cần thư viện `sentencepiece` để `transformers` chuyển sang tokenizer nhanh. Token sinh ra giống hệt tokenizer của `bge-reranker-v2-m3` (984/984 cặp thử, cùng file SentencePiece); cặp dài nhất `376` token.
- **Độ trễ:** ngân sách đã chốt ở E3, đo bằng p50 thời gian truy xuất (gồm cả bước dense, khoảng `0.2 s`). Ước tính từ tốc độ dựng collection v2 (khoảng `0.6 s` cho mỗi chunk với model cùng cỡ), 20 ứng viên mất khoảng `12 s` mỗi câu; chạy thử 5 câu với `bge-reranker-v2-m3` cho p50 `12.3 s`, gấp 4 lần ngân sách.
- **Số lần thử trên dev:** 2 reranker, cộng 2 lần đo độ phủ ứng viên.

Độ phủ ứng viên đo được (số câu trong 61 câu có chunk đúng nằm trong N ứng viên đầu):

| Nguồn ứng viên | N = 10 | N = 20 | N = 30 |
|---|---:|---:|---:|
| dense (`e2b`) | 55 | 57 | 57 |
| hybrid âm tiết (`e3a`) | 57 | 58 | 59 |

Theo cách chọn ở trên: **hybrid, 20 ứng viên** (58/61, kém phương án tốt nhất 1 câu). So với dense 20, hybrid 20 phủ thêm `g051`; `g053` và `g055` không có chunk đúng trong 30 ứng viên của nguồn nào, nên reranker không cứu được hai câu này.

### Kết quả trên tập `dev` (61 câu trong phạm vi, cùng 368 chunk `E1`)

| Chỉ số | `e2b` (dense) | `bge-reranker-v2-m3` | Δ (CI 95% theo cặp) | `Vietnamese_Reranker` | Δ (CI 95% theo cặp) |
|---|---:|---:|---|---:|---|
| Hit@1 | 70.5% | 68.8% | -1.6% [-13.1%, +9.8%] | 77.0% | +6.6% [-3.3%, +18.0%] |
| Hit@3 | 80.3% | 85.2% | +4.9% [-1.6%, +13.1%] | 86.9% | +6.6% [-1.6%, +16.4%] |
| Hit@5 | 85.2% | 90.2% | +4.9% [+0.0%, +11.5%] | 93.4% | **+8.2%** [+1.6%, +16.4%] |
| Hit@10 | 90.2% | 93.4% | +3.3% [-3.3%, +9.8%] | 93.4% | +3.3% [-3.3%, +9.8%] |
| MRR@10 | 0.7706 | 0.7842 | +0.0137 [-0.0574, +0.0929] | 0.8262 | +0.0557 [-0.0130, +0.1443] |
| nDCG@10 | 0.7655 | 0.7797 | +0.0142 [-0.0353, +0.0695] | 0.8002 | +0.0348 [-0.0105, +0.0904] |
| EvRecall@5 | 80.3% | 84.4% | +4.1% [-0.3%, +9.3%] | 85.8% | **+5.5%** [+0.3%, +11.8%] |
| Token@5 | 1851.4 | 1932.2 | **+80.8** [+22.3, +146.5] | 1863.2 | +11.7 [-50.4, +77.3] |
| Hit@5 `lookup` (22 câu) | 100% | 100% | +0.0% [+0.0%, +0.0%] | 100% | +0.0% [+0.0%, +0.0%] |
| Hit@5 `lay_symptom` (26 câu) | 69.2% | 80.8% | +11.5% [+0.0%, +23.1%] | 84.6% | **+15.4%** [+3.9%, +30.8%] |
| Hit@5 `differential` (13 câu) | 92.3% | 92.3% | +0.0% [+0.0%, +0.0%] | 100% | +7.7% [+0.0%, +23.1%] |

- **Kết luận: chọn `AITeamVN/Vietnamese_Reranker` (`e4b_rerank_vi`) cho cấu hình đo chất lượng.**
  - CI của ΔHit@5 nằm hẳn trên 0 và MRR@10 không giảm (`+0.0557`), đúng tiêu chí đã chốt. Hit@5 thêm 5 câu đạt, không câu nào mất.
  - `bge-reranker-v2-m3` không đạt: cận dưới CI của ΔHit@5 bằng đúng 0 (thêm 3 câu, không mất câu nào), và CI của ΔMRR@10 chứa 0.
  - Chỉ một reranker đạt nên không phải chọn giữa hai bản. So cặp trực tiếp hai bản cũng chưa phân định: ΔHit@5 `+3.3%` [+0.0%, +8.2%], ΔMRR@10 `+0.0420` [-0.0280, +0.1112].
- **Độ trễ vượt ngân sách:**
  - p50 thời gian truy xuất là `13.7 s` mỗi câu (p95 `15.3 s`), với `bge-reranker-v2-m3` là `13.5 s`. Con số này gấp hơn 4.5 lần ngân sách `3 s`; dense `e2b` chỉ mất `0.19 s`.
  - Theo tiêu chí đã chốt ở E3, reranker được giữ trong cấu hình đo chất lượng, còn khi chat trên CPU thì tắt mặc định. Khi không có reranker, cấu hình tốt nhất vẫn là dense `e2b`.
- **Mức độ chắc chắn:**
  - Đã so 2 reranker với `e2b` trên cùng tập dev. Hiệu chỉnh cho 2 lần so sánh (CI 97.5%, bootstrap 10000 lần), ΔHit@5 của `Vietnamese_Reranker` vẫn nằm hẳn trên 0 (`+8.2%` [+1.6%, +16.4%]).
  - Khi đổi seed (20 seed), cận dưới CI 95% của ΔHit@5 dao động từ `+1.6%` đến `+3.3%`. Với `bge-reranker-v2-m3`, cận dưới này bằng 0 ở cả 20 seed.
  - ΔMRR@10 của cả hai reranker cùng chiều tăng nhưng CI chứa 0. Với `Vietnamese_Reranker`, EvRecall@5 và Hit@5 `lay_symptom` có CI nằm hẳn trên 0.
  - `Vietnamese_Reranker` được chọn vì đạt tiêu chí so với mốc `e2b`. So cặp trực tiếp chưa cho thấy bản này hơn `bge-reranker-v2-m3`.
- **Kiểm tra cài đặt:** ở cả hai lần chạy, mọi chunk trong top-10 của 72 câu đều nằm trong 20 ứng viên đầu của hybrid (đối chiếu với lần đo độ phủ 30 ứng viên). Như vậy reranker chỉ đổi thứ tự trong đúng nhóm ứng viên đã chọn.

### Phân tích các câu đổi kết quả
Các số dưới đây là của `Vietnamese_Reranker` so với dense `e2b`, trừ khi ghi rõ.

- **Giữ phần lợi của hybrid ở `lay_symptom`:** 9 câu lên hạng, 3 câu xuống hạng; Hit@5 `69.2% → 84.6%`, MRR@10 `0.544 → 0.719`.
  - Ba câu mà dense không có chunk đúng trong top-10 lên hạng 1: `g051` (rối loạn phổ tự kỉ), `g068` (ám ảnh – cưỡng bức) và `g085` (nhân cách ranh giới). Trong ứng viên hybrid, chunk đúng của ba câu này ở hạng 10, 2 và 8.
  - Thêm Hit@5 ở `g073` (rối loạn thích ứng, 6 → 3) và `g098` (`differential`, 9 → 4).
- **Không mang theo phần hại của RRF:**
  - 4/5 câu `lookup` bị hybrid làm xuống hạng ở E3 trở lại hạng 1: `g003` (2 → 1), `g024` (4 → 1), `g029` (3 → 1), `g043` (6 → 1).
  - `g007` (lời kể trầm cảm) bị hybrid đẩy ra ngoài top-10, nay lên hạng 1.
  - Lý do: reranker chấm riêng từng cặp câu hỏi – chunk, nên thứ hạng không còn phụ thuộc vào việc chunk có mặt ở cả hai nhánh hay không.
- **Chunk "hút" truy vấn bị đẩy khỏi top-3** với cả hai reranker:
  - Chunk tiêu chuẩn `Ỉa đùn` nằm trong top-3 ở 0/26 câu lời kể (dense: 5/26); `Đái dầm` ở 0/26 (dense: 2/26).
  - Hai chunk này vẫn còn trong top-10 ở một số câu (3/26 và 7/26), nhưng không còn nằm trong 3 chunk đưa cho LLM.
- **4 câu còn trượt, 3 câu do bước tạo ứng viên:**
  - `g053` và `g055` không có chunk đúng trong 30 ứng viên của nguồn nào; `g057` có chunk đúng ở hạng 24 của hybrid, nằm ngoài 20 ứng viên.
  - Ở `g055` và `g057`, top-1 là một rối loạn lân cận: `Tâm thần phân liệt` thay cho `Rối loạn cảm xúc phân liệt`, `Rối loạn trầm cảm dai dẳng` thay cho `Rối loạn khí sắc chu kì`.
  - `g053` kể triệu chứng loạn thần sau cú sốc mất người thân, nhưng top-3 thuộc giai đoạn trầm cảm, stress sau sang chấn và stress cấp; chunk đúng thuộc `Rối loạn loạn thần ngắn`.
- **`g072` là câu duy nhất reranker làm trượt:** chunk đúng đứng hạng 2 trong ứng viên hybrid, nhưng sau rerank rơi ra ngoài top-10. Top-3 mới gồm:
  - tiêu chuẩn của `Rối loạn stress sau sang chấn`;
  - một chunk tiêu chuẩn khác của chính `Rối loạn stress cấp`, không chứa ba đoạn trích dẫn (giấc mơ đau buồn tái diễn, nhìn thấy chính mình từ góc nhìn người khác, kéo dài từ 3 ngày đến một tháng);
  - `Xung động phóng hỏa`: lời kể có "cháy", "lửa", nên reranker kéo lên một rối loạn chỉ trùng chủ đề bề mặt.
- **`lookup`: 1 câu lên hạng, 2 câu xuống hạng** (`g001` 1 → 5, `g039` 1 → 2).
  - Ở `g001`, 4 chunk tiêu chuẩn `Giai đoạn trầm cảm chủ yếu` trong chương lưỡng cực I và II xếp trên chunk của `Rối loạn trầm cảm chủ yếu`.
  - Các chunk này chứa 94% âm tiết của đoạn trích dẫn nhưng không chứa nguyên văn, nên không được tính là chunk đúng.
  - `bge-reranker-v2-m3` vẫn giữ `g001` ở hạng 1.
- **`bge-reranker-v2-m3` so với `Vietnamese_Reranker`:**
  - bge đẩy `g073` ra ngoài top-10, để `g098` ở hạng 9, và hạ 3 câu `differential` từ hạng 1 xuống hạng 2 (`g094`, `g102`, `g103`). MRR@10 của nhóm `differential` vì vậy giảm `0.874 → 0.758`.
  - Ngữ cảnh top-5 của bge dài hơn dense `80.8` token (CI nằm hẳn trên 0); của `Vietnamese_Reranker` gần như không đổi (`+11.7`).
- **Điểm reranker và câu ngoài phạm vi:**
  - Với ngưỡng vừa đủ loại cả 8 câu `near_domain`, số câu trong phạm vi bị loại nhầm là: 7/61 khi dùng điểm của `bge-reranker-v2-m3`, 28/61 với `Vietnamese_Reranker`, 14/61 với cosine của dense `e2b`.
  - Reranker tắt khi chat trên CPU, nên cổng từ chối vẫn so trên cosine của nhánh dense như đã chốt.
  - Chỉ có 11 câu ngoài phạm vi, nên đây mới là quan sát.

### Hạn chế & hướng cải tiến tiếp theo
- **Độ trễ trên CPU:** khoảng `13.7 s` mỗi câu với 20 ứng viên, nên chưa dùng được khi chat. Các hướng chưa thử:
  - lượng tử hóa int8;
  - giảm còn 10 ứng viên (hybrid 10 phủ 57/61, so với 58/61 của hybrid 20);
  - một reranker nhỏ hơn.

  Mỗi hướng là thêm một lần thử trên dev.
- **Bước tạo ứng viên:** 3/4 câu còn trượt có chunk đúng nằm ngoài 20 ứng viên, nên reranker không cứu được. Dùng 30 ứng viên chỉ phủ thêm `g057`, nhưng chậm thêm khoảng 50%.
- **Không thử viết lại truy vấn bằng LLM:** điều kiện chốt ở E3 là Hit@5 của `lay_symptom` sau reranker vẫn thấp nhất và dưới 80%; đo được `84.6%`.
- **Tiêu chuẩn giai đoạn trầm cảm có ở cả chương trầm cảm lẫn chương lưỡng cực** (`g001`). Golden set chỉ tính chunk của chương trầm cảm, nên khi chấm generation cần xem lại các câu lấy ngữ cảnh từ chương kia.
- Xác nhận lựa chọn reranker trên tập test, cùng với các thay đổi truy xuất khác.

---

## Ngưỡng từ chối sớm (`similarity_cutoff`)

- **Cách đo:** không cần chạy thêm. Ngưỡng được so với cosine top-1 của nhánh dense, trước khi trộn RRF và trước khi rerank.
  - Nhánh này dùng cùng model, cùng collection và cùng câu hỏi với dense `e2b`. Qdrant tìm vét cạn trên 368 điểm (collection chưa dựng HNSW, `indexed_vectors_count = 0`). Vì vậy điểm đem so chính là cột `top1_score` của lần chạy `e2b` trên dev.
  - Với câu bị chặn, hệ thống trả câu từ chối ngay, không gọi LLM và không chạy reranker.
- **Tiêu chí:**
  - Như đã chốt ở E3: chỉ bật khi trên dev không câu trong phạm vi nào bị từ chối nhầm (0/61).
  - Ngoài ra, ngưỡng phải chặn được cả 3 câu `off_domain`; nếu không thì bật cũng không có tác dụng. Khi đó để `null` và để prompt lo phần từ chối.

| Ngưỡng cosine | Trong phạm vi bị từ chối nhầm (/61) | `near_domain` bị chặn (/8) | `off_domain` bị chặn (/3) |
|---|---:|---:|---:|
| 0.20 | 0 | 0 | 2 |
| 0.25 | 0 | 1 | 2 |
| 0.30 | 0 | 5 | 3 |
| **0.33** | **0** | **5** | **3** |
| 0.35 | 0 | 7 | 3 |
| 0.40 | 3 | 7 | 3 |
| 0.45 | 6 | 7 | 3 |
| 0.50 | 18 | 8 | 3 |

- **Phân bố điểm:**
  - Câu trong phạm vi: thấp nhất `0.360` (`g024`, một câu `lookup`), trung vị `0.548`.
  - Câu `off_domain`: cao nhất `0.296` (`g119`, hỏi về `git merge` và `git rebase`).
- **Quyết định: bật `similarity_cutoff = 0.33`** cho cấu hình cuối.
  - Mọi ngưỡng từ `0.296` đến `0.360` đều thỏa tiêu chí. Chọn điểm giữa (`0.328`, làm tròn thành `0.33`), để ngưỡng cách đều câu `off_domain` cao nhất và câu trong phạm vi thấp nhất, mỗi phía khoảng `0.03`.
  - Ngưỡng `0.35` chặn thêm 2 câu `near_domain` trên dev, nhưng chỉ cách câu trong phạm vi thấp nhất `0.01`, nên không chọn.
  - Trên dev, ngưỡng `0.33` chặn 8/11 câu ngoài phạm vi (3/3 `off_domain`, 5/8 `near_domain`) và không từ chối nhầm câu nào.
- **3 câu `near_domain` còn lại đều hỏi về điều trị:** liều Sertraline (`g018`, `0.338`), liều Melatonin và Magie (`g110`, `0.339`), và so sánh DBT với phân tâm học (`g115`, `0.483`).
  - Các câu này nêu đúng tên rối loạn nên cosine cao.
  - `g115` có cosine cao hơn 14/61 câu trong phạm vi, nên không ngưỡng cosine nào chặn được câu này mà không từ chối nhầm.
  - Ba câu này do prompt xử lý. Ở B0, prompt đã từ chối 11/11 câu ngoài phạm vi trên dev.
- **Hạn chế:**
  - Chỉ có 11 câu ngoài phạm vi, và biên mỗi phía chỉ khoảng `0.03`. Câu trong phạm vi của tập test nếu có cosine dưới `0.33` sẽ bị từ chối nhầm, nên khi chạy test cần đếm lại số câu này.
  - Câu có điểm thấp nhất trên dev là một câu `lookup`, không phải câu lời kể. Vì vậy rủi ro từ chối nhầm không chỉ nằm ở nhóm `lay_symptom`.

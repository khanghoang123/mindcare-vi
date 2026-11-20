# Nhật ký tiến độ hàng tuần (Weekly Log)

## Tuần 1: Môi trường, dữ liệu sạch, Baseline Ingestion & Indexing (`B0`)

### Đã hoàn thành
- [x] Chặng 1: Khởi tạo `.gitignore`, `.python-version`, `pyproject.toml`, `.env.example`, `.pre-commit-config.yaml`, `Makefile`, `README.md`, `src/mindcare/__init__.py`
- [ ] Chặng 2: `config.py`, `logging_setup.py`, `exceptions.py`, `llm/` + test gọi Groq/Gemini
- [ ] Chặng 3: Làm sạch dữ liệu DSM-5 + `test_cleaning.py`
- [ ] Chặng 4: Tách đoạn `B0` (`TokenTextSplitter(512, 20)`) + `IngestionPipeline` + cache
- [ ] Chặng 5: Embedding `BAAI/bge-m3` + persist `VectorStoreIndex` ra đĩa
- [ ] Chặng 6: Viết 2 ADR (`0001`, `0002`), kiểm tra `ruff` + `pytest`

### Số liệu đo được (điền ở Chặng 3–5)
- Nguồn chọn trích xuất (`.txt` vs `.pdf`): `...`
- Tổng số trang sau khi làm sạch: `...`
- Tổng số chunk (`b0_token512`): `...`
- Thời gian làm sạch (`clean_data.py`): `...` giây
- Thời gian Ingestion & Embedding (`build_index.py`): `...` giây
- Số lần gọi LLM lúc ingestion (nếu bật `SummaryExtractor`): `...`

### Quan sát & Vấn đề gặp phải (đầu vào cho Tuần 4)
- *(Ghi lại 2–3 ví dụ chunk bị cắt ngang danh sách tiêu chuẩn của `B0` tại đây)*

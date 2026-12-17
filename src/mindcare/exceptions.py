"""Các lớp ngoại lệ (exceptions) dùng chung trong toàn bộ ứng dụng MindCare."""


class MindcareError(Exception):
    """Ngoại lệ gốc cho mọi lỗi nghiệp vụ và cấu hình của MindCare."""


class ConfigError(MindcareError):
    """Lỗi khi đọc biến môi trường hoặc phân tích file cấu hình YAML."""


class LLMUnavailableError(MindcareError):
    """Lỗi khi không thể kết nối hoặc gọi tới nhà cung cấp LLM."""


class RetrievalError(MindcareError):
    """Lỗi trong quá trình truy xuất dữ liệu từ kho vector."""


class ScreeningError(MindcareError):
    """Lỗi dữ liệu hoặc đáp án của bảng hỏi sàng lọc (sai số câu, điểm ngoài thang)."""


class StoreError(MindcareError):
    """Lỗi đọc dữ liệu phiên đã lưu (dòng JSONL hỏng hoặc sai schema)."""

"""Cấu hình trung tâm cho toàn bộ dự án (nơi duy nhất đọc `.env` và `configs/`)."""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from mindcare.exceptions import ConfigError

# Thư mục gốc repo: .../mindcare-vi/src/mindcare/config.py -> lên 3 cấp
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Cấu hình ứng dụng nạp từ biến môi trường và file `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_profile: str = Field(default="groq", alias="LLM_PROFILE")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    hf_token: str = Field(default="", alias="HF_TOKEN")
    qdrant_url: str = Field(default="http://127.0.0.1:6333", alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def configs_dir(self) -> Path:
        return PROJECT_ROOT / "configs"

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index_storage"

    @property
    def optional_hf_token(self) -> str | None:
        """`HF_TOKEN` nếu đã điền trong `.env`; `None` khi để trống hoặc còn giá trị mẫu."""
        token = self.hf_token.strip()
        return token if token and not token.startswith("your_") else None

    def resolve_api_key(self, env_name: str) -> str:
        """Lấy giá trị khóa API theo tên biến trong cấu hình YAML."""
        mapping = {
            "GROQ_API_KEY": self.groq_api_key,
            "GEMINI_API_KEY": self.gemini_api_key,
            "HF_TOKEN": self.hf_token,
        }
        value = mapping.get(env_name, "").strip()
        if not value or value.startswith("your_"):
            raise ConfigError(
                f"Chưa cấu hình khóa API hợp lệ cho biến '{env_name}' trong file .env."
            )
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Trả về thể hiện Settings dùng chung (đã cache)."""
    return Settings()


def load_yaml_config[T: BaseModel](path: str | Path, schema_cls: type[T]) -> T:
    """Đọc file YAML và xác thực bằng schema Pydantic."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    if not config_path.exists():
        raise ConfigError(f"Không tìm thấy file cấu hình: {config_path}")

    try:
        raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"File YAML sai cú pháp ({config_path}): {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ConfigError(f"File YAML phải có cấu trúc dictionary ở cấp gốc: {config_path}")

    try:
        return schema_cls.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigError(f"Cấu hình không hợp lệ trong {config_path}: {exc}") from exc

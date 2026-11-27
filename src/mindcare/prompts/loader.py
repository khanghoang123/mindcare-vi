"""Nạp và kiểm tra tính hợp lệ cho các file prompt có phiên bản (`.md` kèm YAML front matter)."""

import string
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

from mindcare.exceptions import ConfigError

PROMPTS_DIR = Path(__file__).resolve().parent


class Prompt(BaseModel):
    """Biểu diễn một mẫu prompt đã được kiểm tra phiên bản và biến đầu vào."""

    name: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    variables: list[str] = Field(default_factory=list)
    source: str = Field(default="")
    template: str = Field(..., min_length=1)

    def render(self, **kwargs: str) -> str:
        """Điền giá trị vào các biến trong mẫu prompt."""
        missing = [var for var in self.variables if var not in kwargs]
        if missing:
            raise ConfigError(
                f"Thiếu biến khi render prompt '{self.name}.{self.version}': {missing}"
            )
        return self.template.format(**kwargs)


def _split_front_matter(content: str, file_path: Path) -> tuple[str, str]:
    """Tách phần YAML front matter (kẹp giữa 2 dòng đúng bằng `---`) và phần thân prompt."""
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        raise ConfigError(f"File prompt thiếu dòng mở đầu '---' cho front matter: {file_path}")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        raise ConfigError(f"File prompt thiếu dòng kết thúc '---' cho front matter: {file_path}")

    front_matter_str = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return front_matter_str, body


def _extract_template_variables(template: str) -> set[str]:
    """Trích xuất toàn bộ tên biến `{ten_bien}` có thật trong phần thân prompt."""
    variables: set[str] = set()
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise ConfigError(f"Cú pháp biến định dạng trong prompt không hợp lệ: {exc}") from exc

    for _, field_name, _, _ in parsed:
        if field_name:
            root_name = field_name.split(".")[0].split("[")[0]
            if root_name:
                variables.add(root_name)
    return variables


def load_prompt(ref: str, prompts_dir: Path | None = None) -> Prompt:
    """Đọc file `<ref>.md` (ví dụ `'qa_answer.v1'`), kiểm tra front matter và khớp biến."""
    cleaned_ref = ref.strip()
    if not cleaned_ref or "/" in cleaned_ref or "\\" in cleaned_ref or ".." in cleaned_ref:
        raise ConfigError(f"Tên tham chiếu prompt không hợp lệ: '{ref}'")

    base_dir = prompts_dir or PROMPTS_DIR
    file_path = base_dir / f"{cleaned_ref}.md"
    if not file_path.exists():
        raise ConfigError(f"Không tìm thấy file prompt: {file_path}")

    content = file_path.read_text(encoding="utf-8")
    front_matter_str, body = _split_front_matter(content, file_path)

    try:
        meta = yaml.safe_load(front_matter_str)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Front matter YAML sai cú pháp ({file_path}): {exc}") from exc

    if not isinstance(meta, dict):
        raise ConfigError(f"Front matter phải là cấu trúc dictionary ({file_path}).")

    try:
        prompt = Prompt.model_validate({**meta, "template": body})
    except ValidationError as exc:
        raise ConfigError(f"Metadata hoặc thân prompt không hợp lệ ({file_path}): {exc}") from exc

    expected_ref = f"{prompt.name}.{prompt.version}"
    if expected_ref != cleaned_ref:
        raise ConfigError(
            f"Tên file prompt '{cleaned_ref}.md' không khớp với "
            f"name/version khai báo ('{expected_ref}')."
        )

    declared_vars = set(prompt.variables)
    actual_vars = _extract_template_variables(prompt.template)
    if declared_vars != actual_vars:
        missing_in_body = sorted(declared_vars - actual_vars)
        undeclared_in_meta = sorted(actual_vars - declared_vars)
        raise ConfigError(
            f"Biến khai báo trong prompt '{cleaned_ref}' không khớp với thân mẫu "
            f"(thừa trong YAML: {missing_in_body}, thiếu khai báo trong YAML: {undeclared_in_meta})."
        )

    return prompt

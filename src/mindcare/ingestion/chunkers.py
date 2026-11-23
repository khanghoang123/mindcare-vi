"""Các chiến lược tách đoạn văn bản (Chunking): Baseline B0 theo số lượng token."""

from llama_index.core.node_parser import TokenTextSplitter

from mindcare.exceptions import ConfigError


def token_chunker(
    chunk_size: int = 512,
    chunk_overlap: int = 20,
    separator: str = " ",
) -> TokenTextSplitter:
    """Khởi tạo bộ chia văn bản theo token cho Baseline B0."""
    if chunk_size <= 0:
        raise ConfigError(f"chunk_size phải lớn hơn 0 (nhận được {chunk_size}).")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ConfigError(
            f"chunk_overlap ({chunk_overlap}) phải nằm trong khoảng [0, {chunk_size - 1}]."
        )

    return TokenTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator=separator,
    )

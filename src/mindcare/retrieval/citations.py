"""Định dạng trích dẫn nguồn cho các đoạn văn bản truy xuất từ DSM-5."""

from mindcare.retrieval.base import RetrievedChunk


def format_citation(chunk: RetrievedChunk) -> str:
    """Định dạng nguồn trích dẫn từ metadata của một `RetrievedChunk`.

    - Chunk chưa có metadata rối loạn (`B0`): ``"DSM-5, tr. 34 (b0_token512_0087)"``
    - Chunk có rối loạn/mục (`E1`): ``"Rối loạn trầm cảm chủ yếu, Tiêu chuẩn chẩn đoán, tr. 34"``
    """
    if chunk.disorder:
        parts = [chunk.disorder]
        if chunk.section_type:
            parts.append(chunk.section_type)
        if chunk.page is not None:
            parts.append(f"tr. {chunk.page}")
        return ", ".join(parts)

    if chunk.page is not None:
        return f"DSM-5, tr. {chunk.page} ({chunk.chunk_id})"
    return f"DSM-5 ({chunk.chunk_id})"

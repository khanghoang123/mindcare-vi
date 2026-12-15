"""Bộ truy xuất từ khóa BM25 cho tiếng Việt, tách token theo âm tiết hoặc theo từ."""

import logging
import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

import bm25s
from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode

from mindcare.exceptions import ConfigError, RetrievalError
from mindcare.retrieval.base import RetrievedChunk
from mindcare.retrieval.dense import to_retrieved_chunk
from mindcare.text import tokenize_syllables

logger = logging.getLogger(__name__)
# `bm25s` tự đặt logger của nó ở mức DEBUG; hạ xuống để không lẫn vào log của dự án.
logging.getLogger("bm25s").setLevel(logging.WARNING)

Bm25Tokenizer = Literal["syllable", "word"]

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def _tokenize_words(text: str) -> list[str]:
    """Tách từ bằng `underthesea` (từ ghép nối bằng `_`, ví dụ `rối_loạn`), rồi về chữ thường."""
    # Nạp muộn: chỉ cấu hình tách theo từ mới cần underthesea.
    from underthesea import word_tokenize

    segmented = word_tokenize(unicodedata.normalize("NFC", text), format="text")
    tokens: list[str] = []
    for word in segmented.split():
        # Dấu câu thành khoảng trắng; dấu `_` nối từ ghép được giữ vì thuộc lớp `\w`.
        tokens.extend(piece for piece in _PUNCT_RE.sub(" ", word.casefold()).split() if piece)
    return tokens


def tokenize_for_bm25(text: str, mode: Bm25Tokenizer) -> list[str]:
    """Tách token cho BM25; chunk và câu hỏi luôn đi qua cùng một hàm này."""
    if mode == "syllable":
        return tokenize_syllables(text)
    if mode == "word":
        return _tokenize_words(text)
    raise ConfigError(f"Cách tách token BM25 không hợp lệ: '{mode}'.")


class BM25Retriever:
    """Truy xuất top-k chunk theo điểm BM25 (`bm25s`, tham số mặc định `k1=1.5`, `b=0.75`).

    Chỉ mục dựng trong RAM từ chính danh sách chunk của collection, gồm cả dòng tiêu đề
    `<rối loạn> – <tên mục>` ở đầu mỗi chunk.
    """

    def __init__(
        self,
        nodes: Sequence[TextNode],
        *,
        tokenizer: Bm25Tokenizer = "syllable",
        top_k: int = 3,
    ) -> None:
        if not nodes:
            raise ConfigError("Không có chunk nào để dựng chỉ mục BM25.")
        self._nodes = list(nodes)
        self._tokenizer: Bm25Tokenizer = tokenizer
        self._top_k = top_k

        corpus_tokens = [
            tokenize_for_bm25(node.get_content(metadata_mode=MetadataMode.NONE), tokenizer)
            for node in self._nodes
        ]
        self._bm25 = bm25s.BM25()
        self._bm25.index(corpus_tokens, show_progress=False)
        logger.info(
            "Đã dựng chỉ mục BM25 (%s) cho %d chunk, %d token khác nhau.",
            tokenizer,
            len(self._nodes),
            len(self._bm25.vocab_dict),
        )

    async def aretrieve(self, query: str) -> list[RetrievedChunk]:
        """Truy xuất các chunk có điểm BM25 cao nhất; bỏ chunk 0 điểm (không chung token nào)."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        query_tokens = tokenize_for_bm25(cleaned_query, self._tokenizer)
        if not query_tokens:
            return []

        k = min(self._top_k, len(self._nodes))
        try:
            doc_ids, scores = self._bm25.retrieve([query_tokens], k=k, show_progress=False)
        except Exception as exc:
            raise RetrievalError(f"Lỗi khi truy xuất bằng BM25: {exc}") from exc

        results: list[RetrievedChunk] = []
        for doc_id, score in zip(doc_ids[0], scores[0], strict=True):
            if float(score) <= 0.0:
                continue
            node = self._nodes[int(doc_id)]
            results.append(to_retrieved_chunk(NodeWithScore(node=node, score=float(score))))
        return results

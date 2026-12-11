"""Hàm chuẩn hóa văn bản và các độ đo đánh giá truy xuất thuần Python (không phụ thuộc LlamaIndex)."""

import math
import random
import re
import unicodedata
from collections.abc import Sequence

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Chuẩn hóa văn bản tiếng Việt sang NFC, chữ thường và gộp khoảng trắng."""
    normalized = unicodedata.normalize("NFC", text).casefold()
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def tokenize_syllables(text: str) -> list[str]:
    """Tách văn bản đã chuẩn hóa thành danh sách âm tiết (đã loại dấu câu)."""
    cleaned = _PUNCT_RE.sub(" ", normalize_text(text))
    return [token for token in cleaned.split() if token]


def _normalize_quotes(quotes: Sequence[str]) -> list[str]:
    """Chuẩn hóa danh sách trích dẫn bằng chứng và bỏ các chuỗi rỗng."""
    result: list[str] = []
    for raw in quotes:
        norm = normalize_text(raw)
        if norm:
            result.append(norm)
    return result


def relevance_flags(
    chunk_texts: Sequence[str],
    quotes: Sequence[str],
    *,
    already_normalized: bool = False,
) -> list[int]:
    """Gắn nhãn nhị phân `1/0` cho từng chunk: `1` nếu chứa ít nhất một trích dẫn bằng chứng."""
    norm_quotes = _normalize_quotes(quotes)
    if not norm_quotes:
        return [0] * len(chunk_texts)

    flags: list[int] = []
    for text in chunk_texts:
        haystack = text if already_normalized else normalize_text(text)
        flags.append(1 if any(q in haystack for q in norm_quotes) else 0)
    return flags


def count_relevant_in_corpus(
    corpus_texts: Sequence[str],
    quotes: Sequence[str],
    *,
    already_normalized: bool = False,
) -> int:
    """Đếm số chunk `R` trong toàn bộ corpus chứa ít nhất một trích dẫn bằng chứng."""
    return sum(relevance_flags(corpus_texts, quotes, already_normalized=already_normalized))


def hit_at_k(flags: Sequence[int], k: int) -> float:
    """Trả về `1.0` nếu có ít nhất một chunk liên quan trong `k` kết quả đầu, ngược lại `0.0`."""
    if k <= 0:
        return 0.0
    return 1.0 if any(flag > 0 for flag in flags[:k]) else 0.0


def mrr_at_k(flags: Sequence[int], k: int = 10) -> float:
    """Tính Reciprocal Rank (`1 / rank`) của chunk liên quan đầu tiên trong top-k (`0.0` nếu trượt)."""
    if k <= 0:
        return 0.0
    for rank, flag in enumerate(flags[:k], start=1):
        if flag > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(flags: Sequence[int], n_relevant: int, k: int = 10) -> float:
    """Tính nDCG@k với IDCG lấy tối đa `min(n_relevant, k)` vị trí lý tưởng."""
    if k <= 0 or n_relevant <= 0:
        return 0.0

    dcg = 0.0
    for rank, flag in enumerate(flags[:k], start=1):
        if flag > 0:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(n_relevant, k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def evidence_recall_at_k(
    texts: Sequence[str],
    quotes: Sequence[str],
    k: int = 5,
    *,
    already_normalized: bool = False,
) -> float:
    """Tính tỷ lệ trích dẫn bằng chứng xuất hiện trong top-k chunk (đo việc danh sách bị cắt đôi)."""
    norm_quotes = _normalize_quotes(quotes)
    if k <= 0 or not norm_quotes:
        return 0.0

    top_texts = [t if already_normalized else normalize_text(t) for t in texts[:k]]
    matched = sum(1 for q in norm_quotes if any(q in chunk for chunk in top_texts))
    return matched / len(norm_quotes)


def _linear_percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Tính phân vị tuyến tính (`pct` trong [0, 100]) trên dãy đã sắp xếp tăng dần."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low_idx = int(rank)
    high_idx = min(low_idx + 1, len(sorted_vals) - 1)
    weight = rank - low_idx
    return sorted_vals[low_idx] * (1.0 - weight) + sorted_vals[high_idx] * weight


def bootstrap_ci(
    values: Sequence[float],
    *,
    n: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Tính khoảng tin cậy bootstrap (`1 - alpha`, mặc định 95%) bằng lấy mẫu lại có hoàn lại."""
    if not values or n <= 0:
        return None
    if len(values) == 1:
        val = round(float(values[0]), 4)
        return (val, val)

    rng = random.Random(seed)
    size = len(values)
    sample_means = sorted(sum(rng.choices(values, k=size)) / size for _ in range(n))
    low = _linear_percentile(sample_means, (alpha / 2.0) * 100.0)
    high = _linear_percentile(sample_means, (1.0 - alpha / 2.0) * 100.0)
    return (round(low, 4), round(high, 4))


def paired_bootstrap_ci(
    base: Sequence[float],
    new: Sequence[float],
    *,
    n: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float] | None:
    """Tính `(trung bình hiệu số, cận dưới, cận trên)` bằng bootstrap theo cặp (`new - base`)."""
    if len(base) != len(new):
        raise ValueError(
            f"Hai dãy so sánh theo cặp phải cùng độ dài (base={len(base)}, new={len(new)})."
        )
    if not base or n <= 0:
        return None

    diffs = [float(b) - float(a) for a, b in zip(base, new, strict=True)]
    mean_diff = round(sum(diffs) / len(diffs), 4)
    bounds = bootstrap_ci(diffs, n=n, seed=seed, alpha=alpha)
    if bounds is None:
        return None
    return (mean_diff, bounds[0], bounds[1])

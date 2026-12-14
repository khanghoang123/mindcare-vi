"""Các chiến lược tách đoạn văn bản (Chunking): Baseline B0 theo token và E1 theo cấu trúc."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from llama_index.core.node_parser import TokenTextSplitter
from llama_index.core.schema import TextNode
from llama_index.core.utils import get_tokenizer

from mindcare.exceptions import ConfigError
from mindcare.ingestion.structure_parser import Section
from mindcare.sections import SECTION_TITLES

_CRITERION_START_RE = re.compile(r"^[A-K]\.\s*\S")
_SUB_ITEM_START_RE = re.compile(r"^(?:\d+\.|[a-i]\.)\s*\S")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+")


class _Line(NamedTuple):
    """Một dòng gốc kèm số trang; `repeated=True` là dòng lặp lại để giữ ngữ cảnh."""

    text: str
    page: int
    repeated: bool = False


@dataclass
class _DraftChunk:
    """Chunk tạm trong quá trình tách một khối theo cấu trúc."""

    section: Section
    header: str
    lines: list[_Line]

    def render(self) -> str:
        return _join([self.header], self.lines)

    def page_range(self) -> tuple[int, int]:
        """Trang đầu và trang cuối tính từ các dòng nội dung, bỏ qua dòng lặp lại."""
        pages = [line.page for line in self.lines if not line.repeated]
        if not pages:
            pages = [line.page for line in self.lines]
        return min(pages), max(pages)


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


def _build_header(section: Section) -> str:
    """Dòng tiêu đề đặt ở đầu mỗi chunk E1: `<disorder> – <tên mục>[ – <subsection>]`."""
    base = f"{section.disorder} – {SECTION_TITLES[section.section_type]}"
    if section.subsection:
        return f"{base} – {section.subsection}"
    return base


def _join(prefix: Sequence[str], lines: Sequence[_Line]) -> str:
    """Ghép các dòng tiền tố (tiêu đề, dòng mở đầu tiêu chuẩn) với các dòng nội dung."""
    return "\n".join([*prefix, *(line.text for line in lines)])


def _section_lines(section: Section) -> list[_Line]:
    """Gắn số trang cho từng dòng của khối (`line_pages` cùng độ dài với `lines`)."""
    return [_Line(text, page) for text, page in zip(section.lines, section.line_pages, strict=True)]


def _group_by_regex(lines: Sequence[_Line], pattern: re.Pattern[str]) -> list[list[_Line]]:
    """Chia danh sách dòng thành các nhóm bắt đầu tại những dòng khớp `pattern`."""
    groups: list[list[_Line]] = []
    current: list[_Line] = []
    for line in lines:
        if pattern.match(line.text) and current:
            groups.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        groups.append(current)
    return groups


def _split_long_line(
    line: _Line,
    prefix_lines: Sequence[str],
    max_tokens: int,
    tok_len: Callable[[str], int],
) -> list[_Line]:
    """Cắt một dòng quá dài theo câu (và theo từ làm lưới an toàn cuối) để không vượt `max_tokens`."""
    if tok_len(_join(prefix_lines, [line])) <= max_tokens:
        return [line]

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(line.text) if s]
    if len(sentences) <= 1:
        sentences = line.text.split()

    pieces: list[str] = []
    current = ""
    for part in sentences:
        candidate = f"{current} {part}".strip() if current else part
        if tok_len("\n".join([*prefix_lines, candidate])) <= max_tokens:
            current = candidate
        else:
            if current:
                pieces.append(current)
            if tok_len("\n".join([*prefix_lines, part])) <= max_tokens:
                current = part
            else:
                # Lưới an toàn cuối: cắt theo từ nếu một câu đơn lẻ vẫn vượt ngân sách.
                words = part.split()
                word_buf = ""
                for word in words:
                    w_cand = f"{word_buf} {word}".strip() if word_buf else word
                    if tok_len("\n".join([*prefix_lines, w_cand])) <= max_tokens:
                        word_buf = w_cand
                    else:
                        if word_buf:
                            pieces.append(word_buf)
                        word_buf = word
                current = word_buf
    if current:
        pieces.append(current)
    # Mỗi mảnh giữ số trang của dòng gốc.
    return [line._replace(text=piece) for piece in pieces]


def _pack_units_with_prefix(
    prefix_lines: Sequence[str],
    units: Sequence[Sequence[_Line]],
    max_tokens: int,
    tok_len: Callable[[str], int],
) -> list[list[_Line]]:
    """Gom các đơn vị nhỏ vào từng chunk có chung `prefix_lines`, không vượt `max_tokens`."""
    chunks: list[list[_Line]] = []
    current: list[_Line] = []

    for unit in units:
        if tok_len(_join(prefix_lines, unit)) <= max_tokens:
            if current and tok_len(_join(prefix_lines, [*current, *unit])) <= max_tokens:
                current.extend(unit)
            else:
                if current:
                    chunks.append(current)
                current = list(unit)
        else:
            if current:
                chunks.append(current)
                current = []
            # Đơn vị đơn lẻ vượt ngân sách -> tách nhỏ theo dòng rồi theo câu.
            for line in unit:
                for sub_line in _split_long_line(line, prefix_lines, max_tokens, tok_len):
                    if current and tok_len(_join(prefix_lines, [*current, sub_line])) <= max_tokens:
                        current.append(sub_line)
                    else:
                        if current:
                            chunks.append(current)
                        current = [sub_line]

    if current:
        chunks.append(current)
    return chunks


def _split_oversized_group(
    header: str,
    group_lines: Sequence[_Line],
    *,
    is_criteria: bool,
    max_tokens: int,
    tok_len: Callable[[str], int],
) -> list[list[_Line]]:
    """Tách một tiêu chuẩn (hoặc khối) dài hơn `max_tokens`, lặp lại dòng mở đầu tiêu chuẩn.

    Các dòng đứng trước dòng mở đầu (ví dụ dòng "Mã" của khối nhỏ đã gộp vào) chỉ nằm ở phần đầu.
    """
    lead_idx = None
    if is_criteria:
        lead_idx = next(
            (i for i, line in enumerate(group_lines) if _CRITERION_START_RE.match(line.text)),
            None,
        )

    # Cần còn nội dung sau dòng mở đầu, và dòng mở đầu phải chừa đủ chỗ cho nội dung phía sau.
    if (
        lead_idx is None
        or lead_idx == len(group_lines) - 1
        or tok_len(_join([header], group_lines[: lead_idx + 1])) >= max_tokens - 16
    ):
        sub_units = _group_by_regex(group_lines, _SUB_ITEM_START_RE)
        return _pack_units_with_prefix([header], sub_units, max_tokens, tok_len)

    preamble = list(group_lines[:lead_idx])
    lead_line = group_lines[lead_idx]
    sub_units = _group_by_regex(group_lines[lead_idx + 1 :], _SUB_ITEM_START_RE)
    # Ngân sách tính cả phần mở đầu cho mọi phần, nên các phần sau (không có nó) cũng không vượt.
    prefix = [header, *(line.text for line in preamble), lead_line.text]
    packed = _pack_units_with_prefix(prefix, sub_units, max_tokens, tok_len)

    repeated_lead = lead_line._replace(repeated=True)
    return [
        [*preamble, lead_line, *part] if idx == 0 else [repeated_lead, *part]
        for idx, part in enumerate(packed)
    ]


def _split_section(
    section: Section,
    *,
    max_tokens: int,
    overlap_line_max_tokens: int,
    tok_len: Callable[[str], int],
) -> list[_DraftChunk]:
    """Tách một `Section` thành một hoặc nhiều `_DraftChunk` không vượt `max_tokens`."""
    header = _build_header(section)
    lines = _section_lines(section)
    if tok_len(_join([header], lines)) <= max_tokens:
        return [_DraftChunk(section=section, header=header, lines=lines)]

    is_criteria = section.section_type == "criteria"
    if is_criteria:
        groups = _group_by_regex(lines, _CRITERION_START_RE)
        # Dòng đứng trước tiêu chuẩn đầu tiên (ví dụ dòng "Mã" của khối nhỏ đã gộp vào)
        # đi cùng nhóm tiêu chuẩn đầu tiên, để không bị tách ra thành chunk lẻ.
        if len(groups) > 1 and not _CRITERION_START_RE.match(groups[0][0].text):
            groups = [[*groups[0], *groups[1]], *groups[2:]]
    else:
        groups = [lines]

    chunk_line_lists: list[list[_Line]] = []
    current: list[_Line] = []

    for group in groups:
        if tok_len(_join([header], group)) <= max_tokens:
            if current and tok_len(_join([header], [*current, *group])) <= max_tokens:
                current.extend(group)
            else:
                if current:
                    chunk_line_lists.append(current)
                current = list(group)
        else:
            if current:
                chunk_line_lists.append(current)
                current = []
            chunk_line_lists.extend(
                _split_oversized_group(
                    header,
                    group,
                    is_criteria=is_criteria,
                    max_tokens=max_tokens,
                    tok_len=tok_len,
                )
            )

    if current:
        chunk_line_lists.append(current)

    # Tùy chọn lặp lại dòng cuối của phần trước ở mỗi chỗ cắt bên trong một khối.
    if overlap_line_max_tokens > 0:
        for idx in range(1, len(chunk_line_lists)):
            prev_lines = chunk_line_lists[idx - 1]
            curr_lines = chunk_line_lists[idx]
            if not prev_lines or not curr_lines:
                continue
            prev_last = prev_lines[-1]
            # Phần sau mở đầu bằng dòng tiêu chuẩn lặp lại thì chèn dòng chồng ngay sau dòng đó.
            insert_pos = 1 if curr_lines[0].repeated else 0
            if any(line.text == prev_last.text for line in curr_lines[: insert_pos + 1]):
                continue
            if tok_len(prev_last.text) > overlap_line_max_tokens:
                continue
            candidate = [
                *curr_lines[:insert_pos],
                prev_last._replace(repeated=True),
                *curr_lines[insert_pos:],
            ]
            if tok_len(_join([header], candidate)) <= max_tokens:
                chunk_line_lists[idx] = candidate

    return [
        _DraftChunk(section=section, header=header, lines=part_lines)
        for part_lines in chunk_line_lists
        if part_lines
    ]


def _merge_small_sections(
    sections: Sequence[Section],
    *,
    min_tokens: int,
    tok_len: Callable[[str], int],
) -> list[Section]:
    """Gộp khối có phần nội dung dưới `min_tokens` (không tính dòng tiêu đề) vào khối kề.

    Thứ tự ưu tiên: khối liền trước cùng `(heading_no, subsection)`, khối liền sau cùng phạm vi
    đó, rồi khối liền trước hoặc liền sau cùng `heading_no`. Khối nhận giữ loại mục và metadata
    của mình. Gộp trước khi cắt nên khối kề dài tới đâu cũng gộp được; bước cắt sau đó lo giới
    hạn `max_tokens`.
    """
    if min_tokens <= 0:
        return list(sections)

    def _is_small(sec: Section) -> bool:
        return tok_len("\n".join(sec.lines)) < min_tokens

    def _same_scope(a: Section, b: Section) -> bool:
        return a.heading_no == b.heading_no and a.subsection == b.subsection

    def _concat(first: Section, second: Section, *, keep: Section) -> Section:
        return keep.model_copy(
            update={
                "lines": [*first.lines, *second.lines],
                "line_pages": [*first.line_pages, *second.line_pages],
                "page_start": min(first.page_start, second.page_start),
                "page_end": max(first.page_end, second.page_end),
            }
        )

    pending = list(sections)
    merged: list[Section] = []
    for idx in range(len(pending)):
        sec = pending[idx]
        if not _is_small(sec):
            merged.append(sec)
            continue

        prev = merged[-1] if merged else None
        nxt = pending[idx + 1] if idx + 1 < len(pending) else None
        if prev is not None and _same_scope(prev, sec):
            merged[-1] = _concat(prev, sec, keep=prev)
        elif nxt is not None and _same_scope(sec, nxt):
            pending[idx + 1] = _concat(sec, nxt, keep=nxt)
        elif prev is not None and prev.heading_no == sec.heading_no:
            merged[-1] = _concat(prev, sec, keep=prev)
        elif nxt is not None and nxt.heading_no == sec.heading_no:
            pending[idx + 1] = _concat(sec, nxt, keep=nxt)
        else:
            # Rối loạn chỉ có một khối nhỏ: giữ nguyên.
            merged.append(sec)
    return merged


def structural_chunker(
    sections: Sequence[Section],
    *,
    max_tokens: int = 512,
    min_tokens: int = 64,
    overlap_line_max_tokens: int = 0,
) -> list[TextNode]:
    """Tách danh sách `Section` thành các `TextNode` giữ nguyên dòng gốc, kèm dòng đầu ngữ cảnh.

    Khối có phần nội dung dưới `min_tokens` được gộp vào khối kề của cùng rối loạn trước khi cắt.
    Metadata `page`/`page_end` lấy từ trang của chính các dòng nằm trong chunk.
    """
    if max_tokens <= 0:
        raise ConfigError(f"max_tokens phải lớn hơn 0 (nhận được {max_tokens}).")
    if min_tokens < 0 or min_tokens >= max_tokens:
        raise ConfigError(f"min_tokens ({min_tokens}) phải nằm trong khoảng [0, {max_tokens - 1}].")

    tokenizer = get_tokenizer()

    def tok_len(text: str) -> int:
        return len(tokenizer(text))

    blocks = _merge_small_sections(
        [section for section in sections if section.lines],
        min_tokens=min_tokens,
        tok_len=tok_len,
    )

    drafts: list[_DraftChunk] = []
    for section in blocks:
        drafts.extend(
            _split_section(
                section,
                max_tokens=max_tokens,
                overlap_line_max_tokens=overlap_line_max_tokens,
                tok_len=tok_len,
            )
        )

    nodes: list[TextNode] = []
    for draft in drafts:
        sec = draft.section
        page_start, page_end = draft.page_range()
        metadata: dict[str, object] = {
            "page": page_start,
            "page_end": page_end,
            "group": sec.group,
            "disorder": sec.disorder,
            "subsection": sec.subsection,
            "heading_no": sec.heading_no,
            "section_type": sec.section_type,
        }
        nodes.append(
            TextNode(
                text=draft.render(),
                metadata=metadata,
            )
        )
    return nodes

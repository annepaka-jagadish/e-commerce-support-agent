import re

from ..models import ParsedDocument
from .base import (
    Chunk,
    base_metadata,
    build_chunk_id,
    content_hash,
    count_tokens,
    link_neighbors,
    split_oversized,
)

BOLD_LINE_RE = re.compile(r"^\s*\*\*([^*\n]+?)\*\*\s*$")

PSEUDO_STOPLIST = {
    "note:",
    "note",
    "important:",
    "important",
    "warning:",
    "warning",
    "tip:",
    "tip",
    "example:",
    "example",
    "caution:",
    "caution",
    "results:",
    "output:",
    "input:",
    "explanation:",
    "disclaimer:",
    "pro tip:",
    "see also:",
    "read more:",
    "before:",
    "after:",
}


def detect_pseudo_headings(lines: list[str]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped:
            continue
        m = BOLD_LINE_RE.match(stripped)
        if not m:
            continue
        text = m.group(1).strip()
        if not text or len(text) > 120 or text.lower() in PSEUDO_STOPLIST:
            continue
        out.append((i, text))
    return out


def chunk_structural(
    doc: ParsedDocument,
    *,
    strategy: str = "structural",
    target_max: int = 500,
    min_tokens: int = 80,
) -> list[Chunk]:
    lines = doc.markdown.split("\n")
    heading_at = {h.line_no: h for h in doc.headings}
    pseudo_at = dict(detect_pseudo_headings(lines))

    sections: list[dict] = []
    stack: list[tuple[int, str]] = []
    buf_lines: list[str] = []
    buf_start = 0

    def flush(heading_path_for_buf: list[str], end_line: int) -> None:
        nonlocal buf_lines, buf_start
        body = "\n".join(buf_lines).strip()
        if body:
            sections.append(
                {
                    "heading_path": heading_path_for_buf,
                    "text": body,
                    "char_start": sum(len(x) + 1 for x in lines[:buf_start]),
                    "char_end": sum(len(x) + 1 for x in lines[:end_line]) - 1,
                }
            )
        buf_lines = []

    for i, line in enumerate(lines):
        if i in heading_at:
            flush([t for _, t in stack], i)
            h = heading_at[i]
            while stack and stack[-1][0] >= h.level:
                stack.pop()
            stack.append((h.level, h.text))
            buf_start = i + 1
        elif i in pseudo_at:
            flush([t for _, t in stack], i)
            while stack and stack[-1][0] >= 3:
                stack.pop()
            stack.append((3, pseudo_at[i]))
            buf_start = i + 1
        else:
            buf_lines.append(line)
    flush([t for _, t in stack], len(lines))

    preamble = next((s for s in sections if not s["heading_path"]), None)
    content_sections = [s for s in sections if s["heading_path"]]

    chunks: list[Chunk] = []
    ordinal = 0
    meta = base_metadata(doc)

    def emit(heading_path: list[str], body: str, char_start: int, char_end: int) -> None:
        nonlocal ordinal
        embed = "\n".join([*heading_path, body])
        chunks.append(
            Chunk(
                chunk_id=build_chunk_id(strategy, doc.doc_id, heading_path, ordinal),
                doc_id=doc.doc_id,
                source=doc.source,
                strategy=strategy,
                ordinal=ordinal,
                raw_text=body,
                embed_text=embed,
                heading_path=heading_path,
                metadata=dict(meta),
                char_start=char_start,
                char_end=char_end,
                token_count=count_tokens(body),
                content_hash=content_hash(body),
            )
        )
        ordinal += 1

    if preamble and count_tokens(preamble["text"]) >= 30:
        emit(["Overview"], preamble["text"], preamble["char_start"], preamble["char_end"])

    for s in content_sections:
        if count_tokens(s["text"]) <= target_max:
            emit(s["heading_path"], s["text"], s["char_start"], s["char_end"])
        else:
            for part in split_oversized(s["text"], target_max, overlap_sents=1):
                emit(s["heading_path"] + ["(continued)"], part, s["char_start"], s["char_end"])

    def _is_faq_like(ch: Chunk) -> bool:
        leaf = ch.heading_path[-1] if ch.heading_path else ""
        return leaf.rstrip().endswith("?") or bool(re.match(r"^\d+\.", leaf))

    merged: list[Chunk] = []
    for ch in chunks:
        can_merge = (
            bool(merged)
            and ch.token_count < min_tokens
            and not _is_faq_like(ch)
            and not _is_faq_like(merged[-1])
            and ch.heading_path[:-1] == merged[-1].heading_path[:-1]
            and ch.heading_path != ["Overview"]
        )
        if can_merge:
            prev = merged[-1]
            prev.raw_text = prev.raw_text + "\n\n" + ch.raw_text
            prev.embed_text = prev.embed_text + "\n\n" + ch.raw_text
            prev.char_end = ch.char_end
            prev.token_count = count_tokens(prev.raw_text)
            prev.content_hash = content_hash(prev.raw_text)
        else:
            merged.append(ch)

    for i, ch in enumerate(merged):
        ch.ordinal = i
        ch.chunk_id = build_chunk_id(strategy, ch.doc_id, ch.heading_path, i)
    link_neighbors(merged)

    return merged

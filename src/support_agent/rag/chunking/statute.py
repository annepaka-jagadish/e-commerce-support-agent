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

LABEL_LEAD_RE = re.compile(r"^[\s_*]*\([\s_*]*([A-Za-z]{1,5}|\d{1,3})[\s_*]*\)[\s_*]*")
STEM_TEXT_RE = re.compile(r"(?i)\b(means|includes|shall mean|shall include)\b")


def normalize_label(raw: str) -> str:
    m = re.match(r"^[\s_*]*\([\s_*]*([A-Za-z]{1,5}|\d{1,3})", raw)
    return f"({m.group(1)})" if m else ""


def is_stem_row(text: str) -> bool:
    if STEM_TEXT_RE.search(text[:300]):
        return True
    return text.rstrip().endswith(("—", ":—", ":-", "—:"))


def chunk_statute(
    doc: ParsedDocument, *, strategy: str = "statute", target_max: int = 500
) -> list[Chunk]:
    lines = doc.markdown.split("\n")
    headings = doc.headings

    section_spans: list[dict] = []
    for i, h in enumerate(headings):
        start = h.line_no + 1
        end = headings[i + 1].line_no if i + 1 < len(headings) else len(lines)
        section_spans.append({"heading": h, "text": "\n".join(lines[start:end]).strip()})

    chunks: list[Chunk] = []
    ordinal = 0
    doc_title = doc.title
    base_meta = base_metadata(doc)

    for span in section_spans:
        h = span["heading"]
        text = span["text"]
        if not text:
            continue
        leaf = h.text
        sec_m = re.search(r"Section\s+(\d+[A-Za-z]?)", leaf)
        sec_num = sec_m.group(1) if sec_m else ""

        raw_lines = text.split("\n")
        pre_sub: list[str] = []
        sub_items: list[tuple[str, list[str]]] = []
        current_label: str | None = None
        current_lines: list[str] = []
        for ln in raw_lines:
            stripped = ln.lstrip()
            lm = LABEL_LEAD_RE.match(stripped)
            if lm and (not current_lines or count_tokens("\n".join(current_lines)) > 8):
                if current_label is not None:
                    sub_items.append((current_label, current_lines))
                elif current_lines:
                    pre_sub = current_lines
                current_label = normalize_label(stripped[: lm.end()])
                current_lines = [stripped[lm.end() :].strip() or ln]
            else:
                current_lines.append(ln)
        if current_label is not None:
            sub_items.append((current_label, current_lines))
        elif current_lines:
            pre_sub = current_lines

        stem_text = ""
        if pre_sub and is_stem_row("\n".join(pre_sub)):
            stem_text = "\n".join(pre_sub).strip()

        def _emit(
            heading_path: list[str],
            body: str,
            label: str = "",
            stem: str = "",
            leaf: str = leaf,
            sec_num: str = sec_num,
        ) -> None:
            nonlocal ordinal
            embed_parts = [doc_title, leaf]
            if stem and not body.startswith(stem):
                embed_parts.append(stem)
            embed_parts.append(body)
            embed = "\n".join(embed_parts)
            meta = dict(base_meta)
            meta["section_number"] = sec_num
            meta["provision_label"] = label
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
                    metadata=meta,
                    char_start=0,
                    char_end=0,
                    token_count=count_tokens(body),
                    content_hash=content_hash(body),
                )
            )
            ordinal += 1

        if not sub_items:
            if count_tokens(text) <= target_max:
                _emit([doc_title, leaf], text)
            else:
                for i, part in enumerate(split_oversized(text, target_max, overlap_sents=0)):
                    _emit([doc_title, leaf, f"part {i + 1}"], part)
        else:
            if pre_sub:
                pre_text = "\n".join(pre_sub).strip()
                if count_tokens(pre_text) >= 30:
                    _emit([doc_title, leaf], pre_text)
            for label, body_lines in sub_items:
                body = "\n".join(body_lines).strip()
                if not body:
                    continue
                hp = [doc_title, leaf, label]
                if count_tokens(body) <= target_max:
                    _emit(hp, body, label=label, stem=stem_text)
                else:
                    for i, part in enumerate(split_oversized(body, target_max, overlap_sents=0)):
                        _emit(
                            [*hp, f"part {i + 1}"],
                            part,
                            label=label,
                            stem=stem_text,
                        )

    for i, ch in enumerate(chunks):
        ch.ordinal = i
        ch.chunk_id = build_chunk_id(strategy, ch.doc_id, ch.heading_path, i)
    link_neighbors(chunks)
    return chunks

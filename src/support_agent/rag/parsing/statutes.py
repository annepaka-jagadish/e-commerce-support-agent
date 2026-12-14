import re

from ..models import RawExtraction

DATE_ONLY_RE = re.compile(r"^\d{1,2}(?:st|nd|rd|th)?\s+\w+,?\s+\d{4}$")
SECTION_NUM_IN_HEADER_RE = re.compile(r"Section\s+(\d+[A-Za-z]?)\s*:", re.IGNORECASE)
HEADER_TITLE_RE = re.compile(r"Section\s+\d+[A-Za-z]?\s*:\s*(.+?)(?:\*\*|$)", re.IGNORECASE)
BODY_BOLD_TITLE_RE = re.compile(r"^\*{0,2}(\d+[A-Za-z]?)\.\s+(.+?)(?:\.\*\*|\*\*|—)")


def _is_good_title(t: str) -> bool:
    if not t:
        return False
    t = t.strip().lstrip("*").strip()
    if len(t) < 5 or len(t) > 250:
        return False
    if DATE_ONLY_RE.match(t):
        return False
    return not re.fullmatch(r"[\d\s\W]+", t)


def _strip_statute_headers(text: str) -> str:
    lines = text.split("\n")
    while lines and lines[0].strip().startswith("Act:"):
        lines = lines[1:]
    if lines:
        first = lines[0].strip()
        if (
            len(first) < 500
            and (
                first.startswith("Section ")
                or first.startswith("Chapter ")
                or "| Section " in first
            )
            and SECTION_NUM_IN_HEADER_RE.search(first)
        ):
            lines = lines[1:]
    return "\n".join(lines).strip()


def _extract_title(row: dict, raw_text: str) -> str:
    act_title = (row.get("title") or "").strip()
    st = (row.get("section_title") or "").strip()
    if st and st != act_title and _is_good_title(st):
        return st
    for line in raw_text.split("\n")[:3]:
        m = BODY_BOLD_TITLE_RE.match(line.strip())
        if m and _is_good_title(m.group(2)):
            return m.group(2).strip().rstrip(".- ")
    for line in raw_text.split("\n")[:3]:
        m = HEADER_TITLE_RE.search(line)
        if m and _is_good_title(m.group(1)):
            return m.group(1).strip().rstrip(".- ")
    return ""


def _is_chapter_row(row: dict) -> bool:
    sn = str(row.get("section_number", "")).strip()
    return not sn or not re.match(r"^\d", sn)


def _sec_key(sec: object) -> tuple[int, int, str]:
    s = str(sec or "").strip()
    if s.isdigit():
        return (0, int(s), "")
    m = re.match(r"^(\d+)(.*)$", s)
    if m:
        return (0, int(m.group(1)), m.group(2))
    return (1, 0, s)


def extract_act(rows: list[dict], *, doc_id: str, source_url: str = "") -> RawExtraction:
    act_title = rows[0].get("title", "") or ""
    section_rows = sorted(
        [r for r in rows if not _is_chapter_row(r)],
        key=lambda r: _sec_key(r.get("section_number", "")),
    )
    parts = [f"# {act_title}", ""]
    for r in section_rows:
        sec_num = str(r.get("section_number", "")).strip()
        raw_text = (r.get("text") or "").strip()
        if not raw_text:
            continue
        sec_title = _extract_title(r, raw_text)
        body = _strip_statute_headers(raw_text)
        if not body:
            continue
        head = f"## Section {sec_num}. {sec_title}" if sec_title else f"## Section {sec_num}"
        parts += [head, "", body, ""]
    md = "\n".join(parts).strip() + "\n"
    return RawExtraction(
        doc_id=doc_id,
        source="open_law_act",
        source_url=source_url,
        raw_title=act_title,
        raw_markdown=md,
        extractor="statute_json",
    )


def extract_rbi(rows: list[dict], *, doc_id: str, source_url: str = "") -> RawExtraction:
    title = rows[0].get("title", "") or rows[0].get("instrument_id", "") or ""
    section_rows = sorted(
        [r for r in rows if not _is_chapter_row(r)],
        key=lambda r: _sec_key(r.get("section_number", "")),
    )
    parts = [f"# {title}", ""]
    for r in section_rows:
        sec_num = str(r.get("section_number", "")).strip()
        raw_text = (r.get("text") or "").strip()
        if not raw_text:
            continue
        sec_title = _extract_title(r, raw_text)
        body = _strip_statute_headers(raw_text)
        if not body:
            continue
        if sec_title:
            head = f"## Section {sec_num}. {sec_title}" if sec_num else f"## {sec_title}"
        else:
            head = f"## Section {sec_num}" if sec_num else "## Provision"
        parts += [head, "", body, ""]
    md = "\n".join(parts).strip() + "\n"
    return RawExtraction(
        doc_id=doc_id,
        source="open_law_rbi",
        source_url=source_url,
        raw_title=title,
        raw_markdown=md,
        extractor="statute_json",
    )

import re
import unicodedata
from datetime import date

from ..models import Heading, ParsedDocument, RawExtraction
from ..taxonomy import AuthorityLevel, DocType, Layer
from .language import detect as detect_language

EMPTY_HEADING_LABELS = {
    "table of contents",
    "contents",
    "on this page",
    "navigation",
    "skip to main content",
    "in this article",
    "in this section",
}

MULTILINE_BOILERPLATE = [
    (
        "disclaimer_en",
        re.compile(
            r"^[ \t]*\*{0,2}disclaimer\*{0,2}[ \t]*:[ \t]*"
            r".*?english version.*?prevail[^\n]*"
            r"(?:\n[ \t]+\S[^\n]*)?\n?",
            re.IGNORECASE | re.MULTILINE | re.DOTALL,
        ),
    ),
    (
        "country_flag",
        re.compile(
            r"^[ \t]*to (?:access|view|see|read) in your preferred language[^\n]*\n?",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
]

SINGLE_LINE_BOILERPLATE = [
    ("copyright_amazon", re.compile(r"(?i)^©\s*\d{4}(-\d{4})?.*amazon\.")),
    ("back_to_top", re.compile(r"(?i)^back to top\.?$")),
    ("skip_content", re.compile(r"(?i)^skip to (main )?content$")),
    ("bare_amazon", re.compile(r"(?i)^amazon\.in$")),
]

HELPFUL_Q = re.compile(r"(?i)^was this (information|page|article) helpful\??$")
HELPFUL_OPTION = re.compile(r"(?i)^(yes|no|👍|👎|thumbs up|thumbs down)$")
TRAILING_NAV_START = re.compile(
    r"(?i)^(related (topics|products|articles|searches)|was this helpful|see also|"
    r"you may also like)"
)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
STATUTE_PROTECT = re.compile(r"(?i)\b(section|schedule|rule|regulation)\s+(\d+|[ivx]+)\b")


def _normalize_unicode(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"[\u200b-\u200f\uFEFF]", "", s)


def _normalize_whitespace(s: str) -> str:
    lines = [line.rstrip() for line in s.split("\n")]
    s = "\n".join(lines)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip() + "\n"


def _strip_empty_headings(md: str) -> tuple[str, list[str]]:
    warnings, lines, out = [], md.split("\n"), []
    for i, line in enumerate(lines):
        m = HEADING_RE.match(line)
        if not m:
            out.append(line)
            continue
        level, text = m.group(1), m.group(2).strip()
        if not text:
            warnings.append("empty_heading:<empty>")
            continue
        if text.lower() in EMPTY_HEADING_LABELS:
            warnings.append(f"empty_heading:{text}")
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines):
            m2 = HEADING_RE.match(lines[j])
            if m2 and len(m2.group(1)) <= len(level):
                warnings.append(f"empty_heading:{text}")
                continue
        out.append(line)
    return "\n".join(out), warnings


def _strip_boilerplate(md: str) -> tuple[str, list[str]]:
    warnings = []
    for name, pat in MULTILINE_BOILERPLATE:
        new_md, n = pat.subn("", md)
        if n:
            warnings.append(f"boilerplate:{name}")
            md = new_md
    lines, out, i = md.split("\n"), [], 0
    while i < len(lines):
        if (
            HELPFUL_Q.match(lines[i].strip())
            and i + 2 < len(lines)
            and HELPFUL_OPTION.match(lines[i + 1].strip())
            and HELPFUL_OPTION.match(lines[i + 2].strip())
        ):
            warnings.append("boilerplate:helpful_block")
            i += 3
            continue
        out.append(lines[i])
        i += 1
    md = "\n".join(out)
    lines, out = md.split("\n"), []
    for line in lines:
        s = line.strip()
        if len(s) <= 300 and not STATUTE_PROTECT.search(s):
            hit = False
            for name, pat in SINGLE_LINE_BOILERPLATE:
                if pat.match(s):
                    warnings.append(f"boilerplate:{name}")
                    hit = True
                    break
            if hit:
                continue
        out.append(line)
    return "\n".join(out), warnings


def _strip_trailing_nav(md: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    lines = md.split("\n")
    last_h = -1
    for i, line in enumerate(lines):
        if HEADING_RE.match(line):
            last_h = i
    if last_h < 0:
        return md, warnings
    block = "\n".join(lines[last_h + 1 :]).strip()
    if not block:
        return md, warnings
    if TRAILING_NAV_START.match(block.split("\n", 1)[0].strip()):
        warnings.append("trailing_nav")
        return "\n".join(lines[: last_h + 1]).rstrip() + "\n", warnings
    return md, warnings


def _strip_first_line_if_equals_title(md: str, title: str) -> tuple[str, list[str]]:
    warnings, lines = [], md.split("\n")
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and title.strip() and lines[i].strip() == title.strip():
        warnings.append("first_line_dedupe")
        del lines[i]
        return "\n".join(lines), warnings
    return md, warnings


def _build_headings(md: str) -> list[Heading]:
    out: list[Heading] = []
    for line_no, line in enumerate(md.split("\n")):
        m = HEADING_RE.match(line)
        if m and m.group(2).strip():
            out.append(Heading(level=len(m.group(1)), text=m.group(2).strip(), line_no=line_no))
    return out


def clean(
    raw: RawExtraction,
    *,
    style: str,
    doc_type: DocType,
    layer: Layer,
    store: str,
    authority_level: AuthorityLevel,
    effective_date: date | None = None,
) -> ParsedDocument | None:
    warnings: list[str] = []
    md = _normalize_unicode(raw.raw_markdown)
    md = _normalize_whitespace(md)
    if style == "html":
        md, w = _strip_empty_headings(md)
        warnings += w
        md, w = _strip_boilerplate(md)
        warnings += w
        md, w = _strip_trailing_nav(md)
        warnings += w
        md, w = _strip_first_line_if_equals_title(md, raw.raw_title.strip())
        warnings += w
        md = _normalize_whitespace(md)
    if len(md) < 400:
        return None
    return ParsedDocument(
        doc_id=raw.doc_id,
        source=raw.source,
        doc_type=doc_type,
        layer=layer,
        store=store,
        authority_level=authority_level,
        title=raw.raw_title,
        markdown=md,
        headings=_build_headings(md),
        language=detect_language(md),
        source_url=raw.source_url,
        effective_date=effective_date,
        bytes_in=len(raw.raw_markdown.encode("utf-8")),
        chars_out=len(md),
        warnings=warnings + raw.warnings,
    )

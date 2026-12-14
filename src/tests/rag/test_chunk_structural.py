import re

from support_agent.rag.chunking import chunk_structural
from support_agent.rag.models import Heading, ParsedDocument
from support_agent.rag.taxonomy import AuthorityLevel, DocType, Language, Layer


def _doc(markdown: str, headings: list[Heading]) -> ParsedDocument:
    return ParsedDocument(
        doc_id="test_structural",
        source="amazon_in",
        doc_type=DocType.help_page,
        layer=Layer.L1_HOUSE_HELP,
        store="house",
        authority_level=AuthorityLevel.house_policy,
        title="Test",
        markdown=markdown,
        headings=headings,
        language=Language.en,
        source_url="",
        bytes_in=len(markdown),
        chars_out=len(markdown),
        warnings=[],
    )


def test_two_faq_sections_produce_two_chunks() -> None:
    md = (
        "# Title\n\nIntro text for the page overview section here.\n\n"
        "## 1. What is A?\n\n" + ("This answers A. " * 40) + "\n\n"
        "## 2. What is B?\n\n" + ("This answers B. " * 40) + "\n"
    )
    headings = [
        Heading(level=1, text="Title", line_no=0),
        Heading(level=2, text="1. What is A?", line_no=4),
        Heading(level=2, text="2. What is B?", line_no=8),
    ]
    chunks = chunk_structural(_doc(md, headings))
    leaves = [c.heading_path[-1] for c in chunks if c.heading_path]
    assert "1. What is A?" in leaves
    assert "2. What is B?" in leaves
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_prev_next_chain() -> None:
    md = (
        "# T\n\n" + ("word " * 200) + "\n"
        "## A\n\n" + ("word " * 200) + "\n"
        "## B\n\n" + ("word " * 200) + "\n"
    )
    headings = [
        Heading(level=1, text="T", line_no=0),
        Heading(level=2, text="A", line_no=3),
        Heading(level=2, text="B", line_no=6),
    ]
    chunks = chunk_structural(_doc(md, headings))
    for i, c in enumerate(chunks):
        assert c.prev_chunk_id == (chunks[i - 1].chunk_id if i > 0 else None)
        assert c.next_chunk_id == (chunks[i + 1].chunk_id if i < len(chunks) - 1 else None)


def test_stable_chunk_ids() -> None:
    md = "# T\n\n" + ("alpha beta gamma delta " * 60) + "\n"
    headings = [Heading(level=1, text="T", line_no=0)]
    doc = _doc(md, headings)
    first = chunk_structural(doc)
    second = chunk_structural(doc)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_size_bounded() -> None:
    long_body = ("Sentence one is here. " * 200) + "\n"
    md = "# T\n\n" + long_body
    headings = [Heading(level=1, text="T", line_no=0)]
    chunks = chunk_structural(_doc(md, headings), target_max=200)
    for c in chunks:
        assert c.token_count <= 400, f"chunk {c.ordinal} has {c.token_count} tokens"
    assert not any(re.match(r"^\s*$", c.raw_text) for c in chunks)

from support_agent.rag.chunking import chunk_statute
from support_agent.rag.models import Heading, ParsedDocument
from support_agent.rag.taxonomy import AuthorityLevel, DocType, Language, Layer


def _statute_doc(markdown: str, headings: list[Heading]) -> ParsedDocument:
    return ParsedDocument(
        doc_id="test_statute",
        source="open_law_act",
        doc_type=DocType.statute,
        layer=Layer.L2_LAW,
        store="house",
        authority_level=AuthorityLevel.law_regulation,
        title="The Test Act, 2020",
        markdown=markdown,
        headings=headings,
        language=Language.en,
        source_url="",
        bytes_in=len(markdown),
        chars_out=len(markdown),
        warnings=[],
    )


def test_provisions_separate() -> None:
    # Notebook behavior: first sub-item may be folded into pre_sub; from the
    # second onwards, each labelled line becomes its own chunk.
    md = (
        "# The Test Act, 2020\n\n"
        "## Section 2. Definitions\n\n"
        '(i) "consumer" means any person who buys goods for consideration;\n\n'
        '(ii) "service" means any service made available to potential users;\n\n'
        '(iii) "trader" means a person who sells or distributes goods;\n'
    )
    headings = [
        Heading(level=1, text="The Test Act, 2020", line_no=0),
        Heading(level=2, text="Section 2. Definitions", line_no=2),
    ]
    chunks = chunk_statute(_statute_doc(md, headings))
    labels = [c.metadata.get("provision_label") for c in chunks]
    labels = [lbl for lbl in labels if lbl]
    assert "(ii)" in labels
    assert "(iii)" in labels
    for c in chunks:
        if c.metadata.get("section_number"):
            assert c.metadata["section_number"] == "2"


def test_section_number_and_citation_in_heading_path() -> None:
    md = (
        "# The Test Act, 2020\n\n"
        "## Section 5. Composition\n\n"
        + ("The Authority shall consist of a Chief Commissioner. " * 40)
        + "\n"
    )
    headings = [
        Heading(level=1, text="The Test Act, 2020", line_no=0),
        Heading(level=2, text="Section 5. Composition", line_no=2),
    ]
    chunks = chunk_statute(_statute_doc(md, headings))
    assert chunks
    c = chunks[0]
    assert c.metadata["section_number"] == "5"
    assert c.heading_path[0] == "The Test Act, 2020"
    assert "Section 5. Composition" in c.heading_path


def test_prev_next_chain_statute() -> None:
    md = (
        "# T\n\n"
        "## Section 1. A\n\n" + ("a " * 300) + "\n\n"
        "## Section 2. B\n\n" + ("b " * 300) + "\n"
    )
    headings = [
        Heading(level=1, text="T", line_no=0),
        Heading(level=2, text="Section 1. A", line_no=2),
        Heading(level=2, text="Section 2. B", line_no=5),
    ]
    chunks = chunk_statute(_statute_doc(md, headings))
    for i, c in enumerate(chunks):
        assert c.prev_chunk_id == (chunks[i - 1].chunk_id if i > 0 else None)
        assert c.next_chunk_id == (chunks[i + 1].chunk_id if i < len(chunks) - 1 else None)

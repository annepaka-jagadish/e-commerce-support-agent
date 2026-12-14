from support_agent.rag.chunking import chunk_structural
from support_agent.rag.enrich import enrich_all
from support_agent.rag.models import Heading, ParsedDocument
from support_agent.rag.taxonomy import AuthorityLevel, DocType, Language, Layer


def _help_doc(markdown: str, headings: list[Heading], title: str = "T") -> ParsedDocument:
    return ParsedDocument(
        doc_id="test_help",
        source="amazon_in",
        doc_type=DocType.help_page,
        layer=Layer.L1_HOUSE_HELP,
        store="house",
        authority_level=AuthorityLevel.house_policy,
        title=title,
        markdown=markdown,
        headings=headings,
        language=Language.en,
        source_url="",
        bytes_in=len(markdown),
        chars_out=len(markdown),
        warnings=[],
    )


def test_topic_returns_and_window_retailer() -> None:
    md = (
        "# Returns\n\n"
        "## 1. What can I return?\n\n"
        "Items identified as returnable within a 10 days return window are eligible.\n"
    )
    headings = [
        Heading(level=1, text="Returns", line_no=0),
        Heading(level=2, text="1. What can I return?", line_no=2),
    ]
    chunks = enrich_all(chunk_structural(_help_doc(md, headings)))
    assert chunks
    c = chunks[0]
    assert c.metadata["topic"] == "returns"
    assert c.metadata["window_source"] == "retailer_reference"


def test_topic_payments_no_window() -> None:
    md = (
        "# Payments\n\n"
        "## Accepted methods\n\n"
        "UPI, cards, net banking, COD, and wallets are supported payment methods.\n"
    )
    headings = [
        Heading(level=1, text="Payments", line_no=0),
        Heading(level=2, text="Accepted methods", line_no=2),
    ]
    chunks = enrich_all(chunk_structural(_help_doc(md, headings)))
    assert chunks[0].metadata["topic"] == "payments"
    assert chunks[0].metadata["window_source"] == "none"


def test_topic_legal_for_statute() -> None:
    md = (
        "# Test Act\n\n"
        "## Section 5. Refund obligations\n\n"
        "The trader shall refund within 14 working days of the request.\n"
    )
    headings = [
        Heading(level=1, text="Test Act", line_no=0),
        Heading(level=2, text="Section 5. Refund obligations", line_no=2),
    ]
    from support_agent.rag.chunking import chunk_statute

    doc = _help_doc(md, headings)
    doc = doc.model_copy(
        update={
            "doc_type": DocType.statute,
            "layer": Layer.L2_LAW,
            "authority_level": AuthorityLevel.law_regulation,
        }
    )
    chunks = enrich_all(chunk_statute(doc))
    assert chunks
    assert chunks[0].metadata["topic"] == "legal"
    assert chunks[0].metadata["window_source"] == "law"


def test_chunk_id_and_content_hash_stable() -> None:
    md = "# Returns\n\n## Q1\n\nReturn within 10 days of delivery for a refund.\n"
    headings = [
        Heading(level=1, text="Returns", line_no=0),
        Heading(level=2, text="Q1", line_no=2),
    ]
    raw = chunk_structural(_help_doc(md, headings))
    enriched = enrich_all(raw)
    assert len(raw) == len(enriched)
    for a, b in zip(raw, enriched, strict=True):
        assert a.chunk_id == b.chunk_id
        assert a.content_hash == b.content_hash
        assert a.raw_text == b.raw_text
        assert a.embed_text == b.embed_text
        assert a.heading_path == b.heading_path
        assert "topic" in b.metadata
        assert "window_source" in b.metadata

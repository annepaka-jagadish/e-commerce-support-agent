from support_agent.rag.chunking import chunk_fixed
from support_agent.rag.models import Heading, ParsedDocument
from support_agent.rag.taxonomy import AuthorityLevel, DocType, Language, Layer


def _doc(markdown: str) -> ParsedDocument:
    return ParsedDocument(
        doc_id="test_fixed",
        source="amazon_in",
        doc_type=DocType.help_page,
        layer=Layer.L1_HOUSE_HELP,
        store="house",
        authority_level=AuthorityLevel.house_policy,
        title="Test",
        markdown=markdown,
        headings=[Heading(level=1, text="Test", line_no=0)],
        language=Language.en,
        source_url="",
        bytes_in=len(markdown),
        chars_out=len(markdown),
        warnings=[],
    )


def test_fixed_produces_multiple_chunks() -> None:
    md = "# T\n\n" + ("This is a real sentence. " * 100) + "\n"
    chunks = chunk_fixed(_doc(md), target_max=100)
    assert len(chunks) >= 2


def test_fixed_bounds() -> None:
    md = ("Sentence one here. Sentence two there. " * 100) + "\n"
    chunks = chunk_fixed(_doc(md), target_max=150, overlap_sents=1)
    for c in chunks:
        assert c.token_count <= 300, f"chunk {c.ordinal} has {c.token_count} tokens"


def test_fixed_prev_next_chain() -> None:
    md = ("Sentence for splitting. " * 200) + "\n"
    chunks = chunk_fixed(_doc(md), target_max=100)
    for i, c in enumerate(chunks):
        assert c.prev_chunk_id == (chunks[i - 1].chunk_id if i > 0 else None)
        assert c.next_chunk_id == (chunks[i + 1].chunk_id if i < len(chunks) - 1 else None)

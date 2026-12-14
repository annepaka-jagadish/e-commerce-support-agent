from support_agent.rag.chunking.base import Chunk
from support_agent.rag.indexing.nodes import chunk_to_node


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="abc123",
        doc_id="doc1",
        source="amazon_in",
        strategy="structural",
        ordinal=0,
        raw_text="Return within 10 days.",
        embed_text="Returns FAQ\nQ1\nReturn within 10 days.",
        heading_path=["Returns FAQ", "Q1"],
        metadata={
            "doc_type": "help_page",
            "layer": "l1_house_help",
            "store": "house",
            "authority_level": "house_policy",
            "language": "en",
            "source_url": "",
            "title": "Returns FAQ",
            "effective_date": None,
            "topic": "returns",
            "window_source": "retailer_reference",
        },
        char_start=0,
        char_end=40,
        token_count=10,
        content_hash="deadbeef",
        prev_chunk_id=None,
        next_chunk_id="def456",
    )


def test_node_id_matches_chunk_id() -> None:
    node = chunk_to_node(_chunk())
    assert node.id_ == "abc123"


def test_node_text_is_embed_text() -> None:
    node = chunk_to_node(_chunk())
    assert node.text == "Returns FAQ\nQ1\nReturn within 10 days."


def test_raw_text_in_metadata() -> None:
    node = chunk_to_node(_chunk())
    assert node.metadata["raw_text"] == "Return within 10 days."
    assert node.metadata["topic"] == "returns"
    assert node.metadata["heading_path"] == ["Returns FAQ", "Q1"]


def test_all_metadata_excluded_from_embed() -> None:
    node = chunk_to_node(_chunk())
    assert set(node.excluded_embed_metadata_keys) == set(node.metadata.keys())


def test_get_content_equals_text() -> None:
    """Since all metadata is excluded, get_content == text."""
    node = chunk_to_node(_chunk())
    assert node.get_content() == node.text

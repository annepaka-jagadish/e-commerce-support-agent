import uuid

import pytest
from llama_index.core.schema import TextNode
from qdrant_client import QdrantClient

from support_agent.rag.indexing.store import build_vector_store


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(":memory:")


@pytest.fixture
def store(client: QdrantClient):
    return build_vector_store("test_coll", client=client, enable_hybrid=False)


def _node(node_id: str, text: str) -> TextNode:
    return TextNode(
        id_=str(uuid.uuid5(uuid.NAMESPACE_URL, node_id)),
        text=text,
        embedding=[0.1] * 8,
        metadata={"topic": "returns"},
        excluded_embed_metadata_keys=["topic"],
    )


def test_add_and_count(client: QdrantClient, store) -> None:
    store.add([_node("a", "hello"), _node("b", "world")])
    assert client.count("test_coll").count == 2


def test_upsert_same_id(client: QdrantClient, store) -> None:
    store.add([_node("a", "hello")])
    store.add([_node("a", "hello updated")])
    assert client.count("test_coll").count == 1


def test_delete_by_filter(client: QdrantClient, store) -> None:
    store.add([_node("a", "one"), _node("b", "two")])
    client.delete(
        collection_name="test_coll",
        points_selector=[str(uuid.uuid5(uuid.NAMESPACE_URL, "a"))],
    )
    assert client.count("test_coll").count == 1

from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from ...core.config import Settings
from .schema import dense_vector_name, payload_indexes, sparse_vector_name


def build_qdrant_client(settings: Settings) -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def build_vector_store(
    collection: str,
    *,
    client: QdrantClient,
    enable_hybrid: bool = True,
) -> QdrantVectorStore:
    return QdrantVectorStore(
        collection_name=collection,
        client=client,
        enable_hybrid=enable_hybrid,
        fastembed_sparse_model="Qdrant/bm25" if enable_hybrid else None,
        dense_vector_name=dense_vector_name,
        sparse_vector_name=sparse_vector_name,
        batch_size=100,
        text_key="text",
        # Qdrant's annotation incorrectly types field_name as PayloadSchemaType.
        payload_indexes=payload_indexes(),  # type: ignore[arg-type]
    )

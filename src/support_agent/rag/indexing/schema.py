from typing import TypedDict

from qdrant_client.models import PayloadSchemaType

dense_vector_name = "dense"
sparse_vector_name = "sparse"


class PayloadIndex(TypedDict):
    field_name: str
    field_schema: PayloadSchemaType


def collection_name(model_id: str, strategy: str) -> str:
    """rag_<model_short>_<strategy> — one collection per (model, strategy).
    Different model or strategy => different collection, always schema-safe."""
    model_short = model_id.split("/")[-1].replace(".", "-")
    return f"rag_{model_short}_{strategy}"


def payload_indexes() -> list[PayloadIndex]:
    return [
        {"field_name": "doc_type", "field_schema": PayloadSchemaType.KEYWORD},
        {"field_name": "layer", "field_schema": PayloadSchemaType.INTEGER},
        {"field_name": "store", "field_schema": PayloadSchemaType.KEYWORD},
        {"field_name": "authority_level", "field_schema": PayloadSchemaType.KEYWORD},
        {"field_name": "language", "field_schema": PayloadSchemaType.KEYWORD},
        {"field_name": "topic", "field_schema": PayloadSchemaType.KEYWORD},
        {"field_name": "window_source", "field_schema": PayloadSchemaType.KEYWORD},
        {"field_name": "source", "field_schema": PayloadSchemaType.KEYWORD},
    ]

from llama_index.core.schema import TextNode

from ..chunking.base import Chunk


def chunk_to_node(chunk: Chunk) -> TextNode:
    """Convert a Chunk to a TextNode.

    - id_ = chunk_id (idempotent upsert)
    - text = embed_text (heading prefix + raw text) — what gets embedded AND retrieved
    - raw_text goes in metadata (clean text without heading prefix)
    - excluded_embed_metadata_keys = all keys, so nothing extra is embedded
    """
    metadata = {
        **chunk.metadata,
        "raw_text": chunk.raw_text,
        "doc_id": chunk.doc_id,
        "source": chunk.source,
        "strategy": chunk.strategy,
        "heading_path": list(chunk.heading_path),
        "content_hash": chunk.content_hash,
        "prev_chunk_id": chunk.prev_chunk_id,
        "next_chunk_id": chunk.next_chunk_id,
    }

    excluded_embed = list(metadata.keys())
    excluded_llm = ["raw_text", "content_hash", "prev_chunk_id", "next_chunk_id"]

    return TextNode(
        id_=chunk.chunk_id,
        text=chunk.embed_text,
        metadata=metadata,
        excluded_embed_metadata_keys=excluded_embed,
        excluded_llm_metadata_keys=excluded_llm,
    )

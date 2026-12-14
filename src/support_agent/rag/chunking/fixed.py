from ..models import ParsedDocument
from .base import (
    Chunk,
    base_metadata,
    build_chunk_id,
    content_hash,
    count_tokens,
    link_neighbors,
    split_oversized,
)


def chunk_fixed(
    doc: ParsedDocument,
    *,
    strategy: str = "fixed",
    target_max: int = 400,
    overlap_sents: int = 1,
) -> list[Chunk]:
    parts = split_oversized(doc.markdown, target_max, overlap_sents=overlap_sents)
    meta = base_metadata(doc)
    chunks: list[Chunk] = []
    for i, part in enumerate(parts):
        embed = "\n".join([doc.title, part])
        chunks.append(
            Chunk(
                chunk_id=build_chunk_id(strategy, doc.doc_id, ["fixed"], i),
                doc_id=doc.doc_id,
                source=doc.source,
                strategy=strategy,
                ordinal=i,
                raw_text=part,
                embed_text=embed,
                heading_path=["fixed"],
                metadata=dict(meta),
                char_start=0,
                char_end=0,
                token_count=count_tokens(part),
                content_hash=content_hash(part),
            )
        )
    for i, ch in enumerate(chunks):
        ch.chunk_id = build_chunk_id(strategy, ch.doc_id, ["fixed"], i)
    link_neighbors(chunks)
    return chunks

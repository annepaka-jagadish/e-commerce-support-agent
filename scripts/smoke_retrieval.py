"""Print top-5 for one query against the live corpus."""

from __future__ import annotations

import asyncio
import sys

from support_agent.agent.retrieval.bootstrap import build_retriever
from support_agent.core.config import get_settings


async def main(query: str) -> None:
    retriever = build_retriever(get_settings())
    bundle = await retriever.search([query])
    print(f"status={bundle.status}  latency={bundle.latency_ms}ms")
    for c in bundle.chunks[:5]:
        snippet = c.raw_text[:60].replace("\n", " ")
        leaf = c.heading_path[-1] if c.heading_path else ""
        print(
            f"  {c.rank}. {c.score:.4f}  {c.doc_id}  "
            f"{c.doc_type}/{c.authority_level}  "
            f"{leaf}  |  {snippet}"
        )


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "return window"))

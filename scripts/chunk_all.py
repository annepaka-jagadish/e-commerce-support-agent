"""Run chunker over parsed corpus and write data/chunks/<strategy>/<source>/<doc_id>.jsonl."""

import argparse

from support_agent.rag.chunking import chunk_fixed, select_chunker
from support_agent.rag.enrich import enrich_all
from support_agent.rag.models import ParsedDocument
from support_agent.rag.paths import DATA_DIR


def _load_parsed(source: str) -> list[ParsedDocument]:
    docs: list[ParsedDocument] = []
    d = DATA_DIR / "parsed" / source
    if not d.exists():
        return docs
    for meta_path in sorted(d.glob("*.meta.json")):
        docs.append(ParsedDocument.model_validate_json(meta_path.read_text(encoding="utf-8")))
    return docs


def _write(source: str, doc: ParsedDocument, strategy: str, chunks) -> None:
    out_dir = DATA_DIR / "chunks" / strategy / source
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{doc.doc_id}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")
    print(f"OK  {strategy:10s} {source:15s}/{doc.doc_id[:40]:40s} {len(chunks):>5d} chunks")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--strategy",
        choices=["auto", "fixed"],
        default="auto",
        help="auto = per-doc via select_chunker; fixed = force baseline chunker",
    )
    ap.add_argument(
        "--sources",
        default="amazon_in,catalog,open_law_act,open_law_rbi",
        help="comma-separated source names (subdirs of data/parsed/)",
    )
    args = ap.parse_args()

    totals: dict[str, int] = {}
    for raw_source in args.sources.split(","):
        source = raw_source.strip()
        docs = _load_parsed(source)
        if not docs:
            print(f"SKIP {source}: no parsed docs")
            continue
        for doc in docs:
            chunks = chunk_fixed(doc) if args.strategy == "fixed" else select_chunker(doc)(doc)
            chunks = enrich_all(chunks)
            if not chunks:
                print(f"SKIP {source}/{doc.doc_id}: 0 chunks")
                continue
            strategy = chunks[0].strategy
            _write(source, doc, strategy, chunks)
            totals[strategy] = totals.get(strategy, 0) + 1

    print()
    for strategy, count in sorted(totals.items()):
        out = DATA_DIR / "chunks" / strategy
        print(f"{strategy}: {count} doc files in {out}")


if __name__ == "__main__":
    main()

"""Run the clean pipeline over all sources and write data/parsed/."""

import argparse
import csv
import json

from support_agent.rag.models import ParsedDocument
from support_agent.rag.parsing import clean, extract_act, extract_html, extract_rbi
from support_agent.rag.paths import DATA_DIR, parsed_doc_path, parsed_meta_path
from support_agent.rag.taxonomy import AuthorityLevel, DocType, Layer


def _write(doc: ParsedDocument) -> None:
    parsed_doc_path(doc.source, doc.doc_id).write_text(doc.markdown, encoding="utf-8")
    parsed_meta_path(doc.source, doc.doc_id).write_text(
        doc.model_dump_json(indent=2), encoding="utf-8"
    )
    print(
        f"OK  {doc.source:15s}/{doc.doc_id[:40]:40s} "
        f"{doc.chars_out:>7d}ch  {len(doc.headings):>3d}h  {doc.language.value}"
    )


def _skip(doc_id: str, reason: str) -> None:
    print(f"SKIP {doc_id[:40]:40s} {reason}")


def _dedupe_case_insensitive(
    grouped: dict[str, list[dict]],
) -> dict[str, list[dict]]:
    """Windows filesystems are case-insensitive; two doc_ids differing only
    in case collide on disk. Keep the one with more rows (larger instrument)."""
    deduped: dict[str, tuple[str, list[dict]]] = {}
    for iid, rows in grouped.items():
        key = iid.lower()
        if key not in deduped or len(rows) > len(deduped[key][1]):
            deduped[key] = (iid, rows)
    return {orig: rows for orig, rows in deduped.values()}


def parse_amazon(include_review: bool) -> None:
    audit = DATA_DIR / "manifests" / "amazon_in_audit.csv"
    allowed = {"CORE"} | ({"REVIEW"} if include_review else set())
    with open(audit, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["bucket"] not in allowed:
            continue
        doc_id = r["doc_id"]
        p = DATA_DIR / "raw" / "amazon_in" / f"{doc_id}.html"
        if not p.exists():
            _skip(doc_id, "raw missing")
            continue
        raw = extract_html(
            p.read_bytes(),
            doc_id=doc_id,
            source="amazon_in",
            source_url=r.get("url", ""),
        )
        doc = clean(
            raw,
            style="html",
            doc_type=DocType.help_page,
            layer=Layer.L1_HOUSE_HELP,
            store="house",
            authority_level=AuthorityLevel.house_policy,
        )
        if doc is None:
            _skip(doc_id, "too_short_after_clean")
            continue
        _write(doc)


def parse_catalog() -> None:
    for p in sorted((DATA_DIR / "raw" / "catalog").glob("*.html")):
        raw = extract_html(p.read_bytes(), doc_id=p.stem, source="catalog", source_url="")
        doc = clean(
            raw,
            style="html",
            doc_type=DocType.press_release,
            layer=Layer.L2_LAW,
            store="house",
            authority_level=AuthorityLevel.law_regulation,
        )
        if doc is None:
            _skip(p.stem, "too_short_after_clean")
            continue
        _write(doc)


def parse_acts() -> None:
    path = DATA_DIR / "raw" / "open_law" / "acts_0.jsonl"
    grouped: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            grouped.setdefault(row["act_id"], []).append(row)
    grouped = _dedupe_case_insensitive(grouped)
    for act_id, rows in grouped.items():
        raw = extract_act(rows, doc_id=act_id, source_url=rows[0].get("source_url", ""))
        doc = clean(
            raw,
            style="statute",
            doc_type=DocType.statute,
            layer=Layer.L2_LAW,
            store="house",
            authority_level=AuthorityLevel.law_regulation,
            effective_date=None,
        )
        if doc is None:
            _skip(act_id, "too_short_after_clean")
            continue
        _write(doc)


def parse_rbi() -> None:
    path = DATA_DIR / "raw" / "open_law" / "rbi_0.jsonl"
    grouped: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            iid = row.get("instrument_id") or row.get("title", "")
            if not iid:
                continue
            grouped.setdefault(iid, []).append(row)
    grouped = _dedupe_case_insensitive(grouped)
    for iid, rows in grouped.items():
        raw = extract_rbi(rows, doc_id=iid, source_url=rows[0].get("source_url", ""))
        doc = clean(
            raw,
            style="statute",
            doc_type=DocType.circular,
            layer=Layer.L2_LAW,
            store="house",
            authority_level=AuthorityLevel.law_regulation,
            effective_date=None,
        )
        if doc is None:
            _skip(iid, "too_short_after_clean")
            continue
        _write(doc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-review", action="store_true")
    ap.add_argument("--sources", default="amazon_in,catalog,acts,rbi")
    args = ap.parse_args()
    srcs = set(args.sources.split(","))
    if "amazon_in" in srcs:
        parse_amazon(args.include_review)
    if "catalog" in srcs:
        parse_catalog()
    if "acts" in srcs:
        parse_acts()
    if "rbi" in srcs:
        parse_rbi()


if __name__ == "__main__":
    main()

"""Audit the Amazon.in crawl: dead pages, duplicates, relevance buckets, key-page check."""

import csv
import hashlib
import re
from collections import Counter

import trafilatura

from support_agent.rag import manifest as mf
from support_agent.rag.paths import DATA_DIR, manifest_path, raw_dir

SOURCE = "amazon_in"
CORE = re.compile(
    r"return|refund|replace|cancel|address|deliver|shipping|track|missing|damaged|"
    r"defective|wrong|someone else|pick.?up|a-to-z|invoice|declined|upi|pay on delivery|"
    r"cash on delivery|order|protection|contact",
    re.I,
)
OFF = re.compile(
    r"loan|fastag|lpg|cable|fixed deposit|recharge|bill pay|insurance|education fee|"
    r"pharmacy|fresh|covid|credit card bill|kyc|scam|subscri|warranty|smartphone|"
    r"brand manufacturer|gift card|wallet|cashback|pay later|prime|archived",
    re.I,
)
KEY_PAGES = {
    "202111910": "Returns Policy",
    "202111770": "Refund Policy",
    "202111750": "Replacement Policy",
    "TH6eSTO7A8GMUjgljv": "Cancel Items and Orders",
    "GQT5HV6YYGNDSFNW": "Manage Addresses",
    "GMP8PC8KBY5FCPM2": "Check Status of Your Refund",
    "G5PG8UG3E7SHGKA6": "About Refunds",
    "GRK3YG3G4Y3R4LWJ": "Shipping Speeds and Charges",
    "202054820": "Pay on Delivery",
}


def main() -> None:
    entries = mf.load(manifest_path(SOURCE))
    rdir = raw_dir(SOURCE)
    seen_hash: dict[str, str] = {}
    rows = []
    for doc_id, e in entries.items():
        f = rdir / f"{doc_id}.html"
        if not f.exists():
            continue
        text = (
            trafilatura.extract(
                f.read_text(encoding="utf-8"), output_format="markdown", include_tables=True
            )
            or ""
        )
        words = len(text.split())
        h = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        title = e.title or ""
        dup_of = seen_hash.get(h, "")
        seen_hash.setdefault(h, doc_id)
        if title.startswith("We are sorry") or words < 30:
            bucket = "DEAD"
        elif dup_of:
            bucket = "DUP"
        elif title.startswith("Hello. What can we help"):
            bucket = "HUB"
        elif OFF.search(title):
            bucket = "OFFTOPIC"
        elif CORE.search(title):
            bucket = "CORE"
        else:
            bucket = "REVIEW"
        rows.append((doc_id, title, words, bucket, dup_of, e.depth))

    out = DATA_DIR / "manifests" / "amazon_in_audit.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "title", "words", "bucket", "dup_of", "depth"])
        w.writerows(rows)

    counts = Counter(r[3] for r in rows)
    words_by = Counter()
    for r in rows:
        words_by[r[3]] += r[2]
    print(f"\npages: {len(rows)}   csv: {out}")
    for b in ("CORE", "REVIEW", "OFFTOPIC", "HUB", "DUP", "DEAD"):
        print(f"  {b:9} {counts[b]:4} pages {words_by[b]:8,} words")
    usable = words_by["CORE"] + words_by["REVIEW"]
    print(f"\nest. chunks (CORE+REVIEW, ~300 words/chunk): {usable // 300}")

    print("\nkey pages:")
    for node, name in KEY_PAGES.items():
        print(f"  {'OK     ' if node in entries else 'MISSING'} {node}  {name}")

    for b in ("REVIEW", "DEAD"):
        print(f"\n--- {b} ---")
        for r in rows:
            if r[3] == b:
                print(f"  {r[0]}  {r[1]}  ({r[2]} words)")


if __name__ == "__main__":
    main()

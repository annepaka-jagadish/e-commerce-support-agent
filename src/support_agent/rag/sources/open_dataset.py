"""Layer 2: pull consumer-relevant Acts and RBI instruments from the Open India Law dataset.

Data: Open India Law by Vaquill AI, CC BY 4.0 (attribute in README).
Underlying legal text is a Government work.
"""

import json
import re

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from support_agent.rag import manifest as mf
from support_agent.rag.paths import manifest_path, raw_dir

REPO = "vaquill/open-india-law"
SOURCE = "open_law"
TITLE_COLS = ("title", "act_title", "instrument_title", "name")

ACTS = re.compile(
    r"consumer protection act,? 2019|sale of goods act|legal metrology act|"
    r"digital personal data protection act|payment and settlement systems act|"
    r"information technology act,? 2000",
    re.I,
)
RBI = re.compile(
    r"^(master direction on regulation of payment aggregator|"
    r"reconciliation of failed transactions at atms|"
    r"master circular on customer service in banks|"
    r"reserve bank of india \(commercial banks .{1,3} responsible business conduct\)|"
    r"master direction .{1,3} reserve bank of india \(internal ombudsman for regulated|"
    r"amendment to master direction on prepaid payment instruments)",
    re.I,
)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:80]


def extract(
    file: str,
    pattern: re.Pattern[str],
    name: str,
    doc_type: str,
    central_only: bool,
    min_year: int = 0,
) -> None:
    path = hf_hub_download(REPO, file, repo_type="dataset")
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    print(f"\n{file}\n  columns: {cols}")
    title_col = next((c for c in TITLE_COLS if c in cols), None)
    if title_col is None:
        print("  no title column found; paste this output back to me")
        return

    stats: dict[str, dict[str, object]] = {}
    out = raw_dir(SOURCE) / f"{name}.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for batch in pf.iter_batches(batch_size=5000):
            for row in batch.to_pylist():
                title = str(row.get(title_col) or "")
                if not pattern.search(title):
                    continue
                year = row.get("year")
                if year is not None and float(year) < min_year:
                    continue
                if central_only and "state" in row and str(row["state"]).lower() != "central":
                    continue
                s = stats.setdefault(title, {"n": 0, "chars": 0, "url": row.get("source_url")})
                s["n"] = int(str(s["n"])) + 1
                s["chars"] = int(str(s["chars"])) + len(str(row.get("text") or ""))
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    mpath = manifest_path(SOURCE)
    for title, s in sorted(stats.items()):
        mf.append(
            mpath,
            mf.ManifestEntry(
                source=SOURCE,
                doc_id=f"{name}:{_slug(title)}",
                url=str(s["url"] or f"hf://datasets/{REPO}/{file}"),
                title=title,
                status=200,
                bytes=int(str(s["chars"])),
                fetched_at=mf.now_iso(),
                fetch_method="hf_dataset",
                layer=2,
                store="n/a",
                doc_type=doc_type,
                license_note="Open India Law (Vaquill AI), CC BY 4.0; text is a Government work",
            ),
        )
        print(f"  {s['n']:5} provisions  {int(str(s['chars'])):9,} chars  {title}")
    print(f"  saved: {out}")


def main() -> None:
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    parquet = [f for f in files if f.endswith(".parquet")]
    leg = [f for f in parquet if "legislation" in f.lower() and "central" in f.lower()]
    rbi = [f for f in parquet if "rbi" in f.lower()]
    if not leg or not rbi:
        print("Expected files not found. Candidates:")
        for f in parquet:
            if any(k in f.lower() for k in ("legislation", "regul", "central", "rbi")):
                print(" ", f)
        return
    for i, f in enumerate(leg):
        extract(f, RBI, f"rbi_{i}", "regulation", central_only=False, min_year=2013)
    for i, f in enumerate(rbi):
        extract(f, RBI, f"rbi_{i}", "regulation", central_only=False)


if __name__ == "__main__":
    main()

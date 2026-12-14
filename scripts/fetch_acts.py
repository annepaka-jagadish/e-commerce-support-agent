"""Extract the core consumer-relevant Acts from the cached central legislation file."""

import json
import re

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from support_agent.rag import manifest as mf
from support_agent.rag.paths import manifest_path, raw_dir

REPO = "vaquill/open-india-law"
SOURCE = "open_law"
WANT = {
    "consumer protection act": 2019,
    "sale of goods act": 1930,
    "legal metrology act": 2009,
    "digital personal data protection act": 2023,
    "payment and settlement systems act": 2007,
    "information technology act": 2000,
}


def match(title: str, year: object) -> bool:
    t = re.sub(r"^the\s+", "", title.strip().lower())
    if "amendment" in t or "rules" in t or "regulations" in t:
        return False
    try:
        y = int(float(str(year)))
    except ValueError:
        return False
    return any(t.startswith(name) and y == yr for name, yr in WANT.items())


path = hf_hub_download(REPO, "in_central_legislation.parquet", repo_type="dataset")
pf = pq.ParquetFile(path)
stats: dict[str, dict] = {}
out = raw_dir(SOURCE) / "acts_0.jsonl"
with out.open("w", encoding="utf-8") as fh:
    for batch in pf.iter_batches(batch_size=5000):
        for r in batch.to_pylist():
            title = str(r.get("title") or "")
            if not match(title, r.get("year")):
                continue
            s = stats.setdefault(title, {"n": 0, "chars": 0, "url": r.get("source_url")})
            s["n"] += 1
            s["chars"] += len(str(r.get("text") or ""))
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

mpath = manifest_path(SOURCE)
for title, s in sorted(stats.items()):
    mf.append(
        mpath,
        mf.ManifestEntry(
            source=SOURCE,
            doc_id=f"acts:{re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')[:80]}",
            url=str(s["url"] or f"hf://datasets/{REPO}"),
            title=title,
            status=200,
            bytes=s["chars"],
            fetched_at=mf.now_iso(),
            fetch_method="hf_dataset",
            layer=2,
            store="n/a",
            doc_type="act",
            license_note="Open India Law (Vaquill AI), CC BY 4.0; text is a Government work",
        ),
    )
    print(f"{s['n']:5} sections {s['chars']:9,} chars  {title}")
print("saved:", out)

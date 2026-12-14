"""Probe the RBI file: which instruments mention the topics our agent needs?"""

import re
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

path = hf_hub_download("vaquill/open-india-law", "in_rbi_regulations.parquet", repo_type="dataset")
pf = pq.ParquetFile(path)
print("rows:", pf.metadata.num_rows)

TOPICS = {
    "failed_txn_tat": re.compile(r"failed transaction|turn.?around time", re.I),
    "unauthorised_liability": re.compile(
        r"unauthori[sz]ed (electronic )?(banking )?transaction|customer liability|"
        r"limiting liability",
        re.I,
    ),
    "ombudsman": re.compile(r"ombudsman", re.I),
    "refund_chargeback": re.compile(r"chargeback|refund", re.I),
    "upi": re.compile(r"\bUPI\b|unified payments", re.I),
    "cod_pa": re.compile(r"payment aggregator|cash on delivery", re.I),
}

titles: Counter[str] = Counter()
subjects: Counter[str] = Counter()
hits: dict[str, Counter[str]] = {k: Counter() for k in TOPICS}
years: dict[str, object] = {}

for batch in pf.iter_batches(batch_size=5000, columns=["title", "legal_subject", "text", "year"]):
    for r in batch.to_pylist():
        t = str(r["title"] or "")
        titles[t] += 1
        subjects[str(r["legal_subject"])] += 1
        years[t] = r["year"]
        txt = str(r["text"] or "")
        for k, rx in TOPICS.items():
            if rx.search(txt) or rx.search(t):
                hits[k][t] += 1

print("distinct titles:", len(titles))
print("\nTop legal_subject values:")
for s, n in subjects.most_common(15):
    print(f"  {n:6} {s}")
for k, c in hits.items():
    print(f"\n=== {k}: {sum(c.values())} provisions in {len(c)} instruments; top 8 ===")
    for t, n in c.most_common(8):
        print(f"  {n:4} [{years.get(t)}] {t[:110]}")

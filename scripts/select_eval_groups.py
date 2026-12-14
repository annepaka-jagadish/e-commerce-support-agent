# scripts/select_eval_groups.py — run once
import json
from pathlib import Path

BUCKET_TAKE = {"B1": 15, "B2": 15, "B3": 16, "B4": 4}
RETRIEVER_DIR = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "retriever"
src = RETRIEVER_DIR / "_candidate_groups.jsonl"
dst = RETRIEVER_DIR / "_eval_groups_50.jsonl"

if not src.is_file():
    raise FileNotFoundError(
        f"Candidate groups not found at {src}. Run `uv run scripts/sample_eval_groups.py` first."
    )

taken = {b: 0 for b in BUCKET_TAKE}
with src.open(encoding="utf-8") as f, dst.open("w", encoding="utf-8") as out:
    for line in f:
        rec = json.loads(line)
        b = rec["bucket"]
        if b in BUCKET_TAKE and taken[b] < BUCKET_TAKE[b]:
            out.write(line)
            taken[b] += 1
print(taken, "->", dst)

"""Show clean text for a few fetched Amazon pages, and save them as .md files."""

import trafilatura

from support_agent.rag.paths import DATA_DIR, raw_dir

IDS = ["202111910", "TH6eSTO7A8GMUjgljv", "GQT5HV6YYGNDSFNW", "GRK3YG3G4Y3R4LWJ"]
out = DATA_DIR / "parsed" / "preview"
out.mkdir(parents=True, exist_ok=True)

for node in IDS:
    f = raw_dir("amazon_in") / f"{node}.html"
    if not f.exists():
        print(f"missing {node}")
        continue
    text = trafilatura.extract(
        f.read_text(encoding="utf-8"),
        output_format="markdown",
        include_tables=True,
    )
    (out / f"{node}.md").write_text(text or "", encoding="utf-8")
    print(f"\n===== {node}: {len((text or '').split())} words =====")
    print((text or "")[:1500])

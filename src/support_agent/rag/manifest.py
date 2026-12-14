"""Append-only JSONL manifest. The last entry per doc_id wins (enables resume)."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    doc_id: str
    url: str
    title: str | None = None
    status: int
    bytes: int = 0
    content_hash: str | None = None
    fetched_at: str
    fetch_method: str = "httpx"
    layer: int
    store: str  # "house" | retailer name | "n/a"
    doc_type: str
    license_note: str = ""
    depth: int | None = None
    discovered_from: str | None = None


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(path: Path) -> dict[str, ManifestEntry]:
    entries: dict[str, ManifestEntry] = {}
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = ManifestEntry.model_validate_json(line)
            entries[e.doc_id] = e
    return entries


def append(path: Path, entry: ManifestEntry) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")

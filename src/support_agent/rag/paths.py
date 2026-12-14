"""Data layout helpers. Raw/parsed/chunks are gitignored; manifests are committed."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"


def raw_dir(source: str) -> Path:
    d = DATA_DIR / "raw" / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def manifest_path(source: str) -> Path:
    d = DATA_DIR / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{source}.jsonl"


def parsed_dir(source: str) -> Path:
    d = DATA_DIR / "parsed" / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def parsed_doc_path(source: str, doc_id: str) -> Path:
    return parsed_dir(source) / f"{doc_id}.md"


def parsed_meta_path(source: str, doc_id: str) -> Path:
    return parsed_dir(source) / f"{doc_id}.meta.json"

"""Fetch catalog items (HTML/PDF) and register manually downloaded files."""

import hashlib

from support_agent.rag import manifest as mf
from support_agent.rag.errors import FetchBlocked
from support_agent.rag.paths import manifest_path, raw_dir
from support_agent.rag.sources.catalog import ITEMS
from support_agent.rag.sources.http import PoliteClient

SOURCE = "catalog"


def fetch(layer: int | None = None, client: PoliteClient | None = None) -> None:
    client = client or PoliteClient()
    rdir, mpath = raw_dir(SOURCE), manifest_path(SOURCE)
    done = mf.load(mpath)
    try:
        for it in ITEMS:
            if layer is not None and it.layer != layer:
                continue
            prev = done.get(it.doc_id)
            if prev and prev.status == 200:
                print(f"[cached] {it.doc_id}")
                continue
            try:
                resp = client.get(it.url)
            except FetchBlocked as e:
                print(f"[failed] {it.doc_id}: {e}")
                if "in a row" in str(e):
                    break
                continue
            if resp.status_code != 200:
                print(f"[failed] {it.doc_id}: HTTP {resp.status_code}")
                continue
            body = resp.content
            ext = "pdf" if body[:4] == b"%PDF" else "html"
            (rdir / f"{it.doc_id}.{ext}").write_bytes(body)
            mf.append(
                mpath,
                mf.ManifestEntry(
                    source=SOURCE,
                    doc_id=it.doc_id,
                    url=it.url,
                    title=it.title,
                    status=200,
                    bytes=len(body),
                    content_hash=hashlib.sha256(body).hexdigest(),
                    fetched_at=mf.now_iso(),
                    layer=it.layer,
                    store=it.store,
                    doc_type=it.doc_type,
                    license_note="Official/public document",
                ),
            )
            print(f"[200] {it.doc_id} ({ext}, {len(body):,} bytes)")
    finally:
        client.close()


def register_manual(layer: int, doc_type: str, store: str = "n/a") -> None:
    """Add manually downloaded files in data/raw/catalog/manual/ to the manifest."""
    mpath = manifest_path(SOURCE)
    done = mf.load(mpath)
    mdir = raw_dir(SOURCE) / "manual"
    mdir.mkdir(exist_ok=True)
    for f in sorted(mdir.iterdir()):
        doc_id = f"manual_{f.stem}"
        if not f.is_file() or doc_id in done:
            continue
        body = f.read_bytes()
        mf.append(
            mpath,
            mf.ManifestEntry(
                source=SOURCE,
                doc_id=doc_id,
                url="manual",
                title=f.stem,
                status=200,
                bytes=len(body),
                content_hash=hashlib.sha256(body).hexdigest(),
                fetched_at=mf.now_iso(),
                fetch_method="manual",
                layer=layer,
                store=store,
                doc_type=doc_type,
                license_note="Manually downloaded from the official source",
            ),
        )
        print(f"[registered] {f.name}")

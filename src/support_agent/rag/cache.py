import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from .paths import DATA_DIR


class _EmbedderProto(Protocol):
    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]: ...


class EmbeddingCache:
    """Content-addressed dense-embedding cache.

    Key: sha256(model_id + "\\n" + text). Path: data/embeddings/<model>/<xx>/<hash>.npz.
    Miss = recompute + write. Corrupt file = miss. No eviction, no TTL.
    Model is in the key, so swapping models is a fresh namespace, not a rebuild.
    """

    def __init__(self, model_id: str, root: Path | None = None) -> None:
        self.model_id = model_id
        safe = model_id.replace("/", "-").replace(":", "-")
        self.root = (root or (DATA_DIR / "embeddings")) / safe
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _text_hash(self, text: str) -> str:
        payload = f"{self.model_id}\n{text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, h: str) -> Path:
        return self.root / h[:2] / f"{h}.npz"

    def _load(self, h: str) -> list[float] | None:
        p = self._path(h)
        if not p.exists():
            return None
        try:
            with np.load(p) as data:
                if str(data["model_id"]) != self.model_id:
                    return None
                return data["dense"].astype(np.float32).tolist()
        except Exception:
            return None

    def _save(self, h: str, embedding: list[float]) -> None:
        p = self._path(h)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            dense=np.asarray(embedding, dtype=np.float32),
            model_id=np.array(self.model_id),
        )
        tmp.replace(p)

    def get_or_embed(self, embed_model: _EmbedderProto, texts: list[str]) -> list[list[float]]:
        """Returns embeddings for all texts. Counters reset per call so hits/misses
        describe THIS call (used by index_all for run summaries)."""
        self.hits = 0
        self.misses = 0
        results: list[list[float] | None] = [None] * len(texts)
        misses: list[tuple[int, str, str]] = []

        for i, text in enumerate(texts):
            h = self._text_hash(text)
            cached = self._load(h)
            if cached is not None:
                results[i] = cached
                self.hits += 1
            else:
                misses.append((i, text, h))

        if misses:
            miss_texts = [m[1] for m in misses]
            miss_embeddings = embed_model.get_text_embedding_batch(miss_texts)
            for (i, _text, h), emb in zip(misses, miss_embeddings, strict=True):
                self._save(h, emb)
                results[i] = emb
                self.misses += 1

        assert all(r is not None for r in results), "cache invariant violated"
        return [r for r in results if r is not None]

"""The on-disk index and hybrid search over it.

Storage is deliberately boring: chunks.jsonl + vectors.npy + manifest.json.
A syllabus is a few thousand chunks at most and brute-force cosine over a
numpy matrix takes well under a millisecond at that size. If this ever needs
to hold a whole university, swap VectorIndex for Qdrant/pgvector; nothing
else has to change.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from studyrag.models import Chunk, Hit
from studyrag.retrieval.embeddings import Embedder
from studyrag.retrieval.lexical import BM25Index


@dataclass
class SearchConfig:
    bm25_k: int = 20
    vector_k: int = 20
    rrf_k: int = 60
    mode: str = "hybrid"  # "hybrid" | "bm25" | "vector"  (the last two are for ablations)


class Index:
    def __init__(self, embedder: Embedder, chunks: list[Chunk] | None = None, vectors: np.ndarray | None = None):
        self.embedder = embedder
        self.chunks: list[Chunk] = chunks or []
        self.vectors = vectors if vectors is not None else np.zeros((0, embedder.dim), np.float32)
        self.bm25 = BM25Index(self.chunks)
        self.version = str(int(time.time()))

    # ------------------------------------------------------------ building

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        # re-ingesting a file replaces its old chunks instead of duplicating them
        sources = {c.source for c in chunks}
        keep = [i for i, c in enumerate(self.chunks) if c.source not in sources]
        self.chunks = [self.chunks[i] for i in keep] + chunks
        new_vecs = self.embedder.embed_docs([c.for_embedding() for c in chunks])
        self.vectors = np.vstack([self.vectors[keep], new_vecs]) if keep else new_vecs
        self.bm25 = BM25Index(self.chunks)
        self.version = str(int(time.time() * 1000))

    def remove_source(self, source: str) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        removed = len(self.chunks) - len(keep)
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, self.embedder.dim), np.float32)
        self.bm25 = BM25Index(self.chunks)
        self.version = str(int(time.time() * 1000))
        return removed

    def sources(self) -> list[dict]:
        out: dict[str, dict] = {}
        for c in self.chunks:
            d = out.setdefault(
                c.source, {"source": c.source, "doc_type": c.doc_type, "chunks": 0, "pages": 0, "tables": 0}
            )
            d["chunks"] += 1
            d["pages"] = max(d["pages"], c.page_end)
            d["tables"] += c.kind == "table"
        return sorted(out.values(), key=lambda d: d["source"])

    # ------------------------------------------------------------ persistence

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        np.save(folder / "vectors.npy", self.vectors)
        manifest = {
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "chunks": len(self.chunks),
            "version": self.version,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))

    @classmethod
    def load(cls, folder: Path, embedder: Embedder) -> Index:
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            return cls(embedder)
        manifest = json.loads(manifest_path.read_text())
        if manifest["embedder"] != embedder.name:
            raise RuntimeError(
                f"index was built with {manifest['embedder']} but the configured embedder is "
                f"{embedder.name}. Re-run `studyrag ingest --rebuild`."
            )
        with open(folder / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        idx = cls(embedder, chunks, np.load(folder / "vectors.npy"))
        idx.version = manifest.get("version", idx.version)
        return idx

    # ------------------------------------------------------------ search

    def search(self, query: str, cfg: SearchConfig, doc_type: str | None = None) -> list[Hit]:
        if not self.chunks:
            return []
        allowed = None
        if doc_type:
            allowed = {i for i, c in enumerate(self.chunks) if c.doc_type == doc_type}

        bm25_ranked: list[int] = []
        vec_ranked: list[int] = []

        if cfg.mode in ("hybrid", "bm25"):
            # over-fetch when filtering so we still end up with bm25_k results
            k = cfg.bm25_k * (3 if allowed is not None else 1)
            bm25_ranked = [i for i, _ in self.bm25.search(query, k) if allowed is None or i in allowed][: cfg.bm25_k]

        if cfg.mode in ("hybrid", "vector"):
            q = self.embedder.embed_query(query)
            sims = self.vectors @ q
            if allowed is not None:
                mask = np.full(len(sims), -np.inf)
                mask[list(allowed)] = 0
                sims = sims + mask
            order = np.argsort(-sims)[: cfg.vector_k]
            vec_ranked = [int(i) for i in order if np.isfinite(sims[i])]

        return rrf_fuse(self.chunks, bm25_ranked, vec_ranked, cfg.rrf_k)


def rrf_fuse(chunks: list[Chunk], bm25_ranked: list[int], vec_ranked: list[int], k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion. Uses ranks, not raw scores, so we never have to
    figure out how a BM25 score of 7.3 compares to a cosine of 0.61."""
    scores: dict[int, float] = {}
    b_rank = {idx: r for r, idx in enumerate(bm25_ranked, 1)}
    v_rank = {idx: r for r, idx in enumerate(vec_ranked, 1)}
    for idx in set(b_rank) | set(v_rank):
        s = 0.0
        if idx in b_rank:
            s += 1 / (k + b_rank[idx])
        if idx in v_rank:
            s += 1 / (k + v_rank[idx])
        scores[idx] = s
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [Hit(chunk=chunks[i], score=scores[i], bm25_rank=b_rank.get(i), vector_rank=v_rank.get(i)) for i in ordered]

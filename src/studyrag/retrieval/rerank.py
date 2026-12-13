"""Second-stage reranking.

Hybrid search gives ~40 decent candidates; a cross-encoder reads query and
passage *together* and is much better at picking the top 5. It's also what
gives us a calibrated-ish score to decide "is there enough evidence to answer".
"""

from __future__ import annotations

import math
from typing import Protocol

from studyrag.models import Hit
from studyrag.retrieval.lexical import tokenize


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=512)
        self.name = model_name

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return hits
        pairs = [(query, h.chunk.for_embedding()) for h in hits]
        logits = self.model.predict(pairs, batch_size=16)
        for h, s in zip(hits, logits):
            # ms-marco cross-encoders output raw logits; squash them to 0..1 so the
            # refusal threshold means the same thing whatever model you swap in
            h.rerank_score = 1 / (1 + math.exp(-float(s)))
            h.score = h.rerank_score
        return sorted(hits, key=lambda h: h.score, reverse=True)


class LexicalReranker:
    """No-model fallback: what fraction of the query's terms does the chunk cover,
    weighted a bit towards the section title. Crude but it gives a 0..1 score."""

    name = "lexical"

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        q = set(tokenize(query))
        if not q:
            return hits
        for h in hits:
            body = set(tokenize(h.chunk.text))
            head = set(tokenize(h.chunk.header))
            cover = len(q & body) / len(q)
            bonus = 0.25 * len(q & head) / len(q)
            h.rerank_score = min(1.0, cover * 0.85 + bonus)
            # keep fused rank as a tie-breaker
            h.score = h.rerank_score + h.score * 0.01
        return sorted(hits, key=lambda h: h.score, reverse=True)


class NoReranker:
    name = "none"

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        for h in hits:
            h.rerank_score = 1.0  # no opinion, never refuse based on it
        return hits


def make_reranker(kind: str, model_name: str) -> Reranker:
    if kind == "cross-encoder":
        return CrossEncoderReranker(model_name)
    if kind == "lexical":
        return LexicalReranker()
    if kind == "none":
        return NoReranker()
    raise ValueError(f"unknown reranker {kind!r}")

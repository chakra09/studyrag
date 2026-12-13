"""BM25 keyword search.

Vectors are great at "explain how paging works" but surprisingly bad at exact
terms students actually type: "SJF", "Banker's", "2079 Q4", "TLB". BM25 catches
those, which is the whole reason this project does hybrid search.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from studyrag.models import Chunk

STOPWORDS = set(
    """a an the and or of to in on for is are was were be been it its this that these those
    with as by at from what which who whom how why when where do does did can could should
    would will shall may might must explain describe define give list write short note notes
    about into than then there their they them i you we he she his her our your me my""".split()
)
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    out = []
    for w in WORD.findall(text.lower()):
        w = w.replace("'s", "")
        if w in STOPWORDS:
            continue
        # very light stemming, enough to match "deadlocks" with "deadlock"
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        corpus = [tokenize(c.for_embedding()) for c in chunks]
        # BM25Okapi blows up on an empty corpus
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        order = scores.argsort()[::-1][:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

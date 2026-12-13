"""Blocks -> Chunks.

Rules, roughly in order of importance:
  * never cross a heading boundary, a chunk belongs to exactly one section
  * tables are their own chunk (splitting a table in half makes both halves useless)
  * in exam papers every question starts a new chunk, so "Q3 from 2079" is one unit
  * otherwise pack paragraphs up to ~chunk_tokens and carry one sentence of
    overlap into the next chunk
"""

from __future__ import annotations

import hashlib
import re

from studyrag.models import Block, Chunk

QUESTION_START = re.compile(r"^(Q\.?\s*\d+|Question\s+\d+|\d{1,2}[\.\)])\s", re.I)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)


def guess_doc_type(filename: str, blocks: list[Block]) -> str:
    name = filename.lower()
    if any(w in name for w in ("exam", "paper", "past", "question", "model-set")):
        return "exam"
    # fallback: lots of "Q1." / "[5 marks]" style lines
    hits = sum(
        1 for b in blocks if QUESTION_START.match(b.text) or re.search(r"\[\s*\d+\s*marks?\s*\]", b.text, re.I)
    )
    return "exam" if hits >= 4 else "notes"


def chunk_blocks(
    blocks: list[Block], source: str, max_tokens: int = 280, overlap_sentences: int = 1
) -> list[Chunk]:
    doc_type = guess_doc_type(source, blocks)
    chunks: list[Chunk] = []
    headings: list[tuple[int, str]] = []  # stack of (level, text)

    buf: list[str] = []
    buf_pages: list[int] = []
    last_page = 1

    def section() -> str:
        return " > ".join(t for _, t in headings)

    def emit(text: str, pages: list[int], kind: str):
        text = text.strip()
        pages = pages or [last_page]
        if len(text) < 20:
            return
        chunks.append(
            Chunk(
                id=_chunk_id(source, len(chunks), text),
                source=source,
                doc_type=doc_type,
                page_start=min(pages),
                page_end=max(pages),
                section=section(),
                text=text,
                kind=kind,
            )
        )

    def flush(keep_overlap: bool = False):
        nonlocal buf, buf_pages
        if not buf:
            return
        kind = "question" if doc_type == "exam" and QUESTION_START.match(buf[0]) else "text"
        emit(" ".join(buf), buf_pages, kind)
        if keep_overlap and overlap_sentences:
            tail = SENTENCE_SPLIT.split(buf[-1])[-overlap_sentences:]
            # the overlap sentence belongs to the previous chunk's page; don't let it
            # stretch the next chunk's page range (citations would say pp. 2-3)
            buf, buf_pages = [" ".join(tail)], []
        else:
            buf, buf_pages = [], []

    for b in blocks:
        last_page = b.page
        if b.kind == "heading":
            flush()
            while headings and headings[-1][0] >= b.level:
                headings.pop()
            headings.append((b.level, b.text))
            continue

        if b.kind == "table":
            flush()
            emit(b.text, [b.page], "table")
            continue

        if doc_type == "exam" and QUESTION_START.match(b.text):
            flush()

        for piece in _split_long(b.text, max_tokens):
            if buf and approx_tokens(" ".join(buf)) + approx_tokens(piece) > max_tokens:
                flush(keep_overlap=doc_type != "exam")
            buf.append(piece)
            buf_pages.append(b.page)

    flush()
    return chunks


def _split_long(text: str, max_tokens: int) -> list[str]:
    """A single giant paragraph still has to fit in a chunk."""
    if approx_tokens(text) <= max_tokens:
        return [text]
    out, cur = [], ""
    for sent in SENTENCE_SPLIT.split(text):
        if cur and approx_tokens(cur + " " + sent) > max_tokens:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def _chunk_id(source: str, n: int, text: str) -> str:
    h = hashlib.sha1(f"{source}:{n}:{text[:200]}".encode()).hexdigest()[:10]
    return f"{n:04d}-{h}"

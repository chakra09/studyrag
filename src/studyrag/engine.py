"""The whole question -> answer path in one place.

    question
      -> cache lookup (exact, then semantic)
      -> hybrid retrieval (BM25 + vectors, fused with RRF)
      -> cross-encoder rerank, keep top final_k
      -> evidence gate: weak evidence = refuse without calling the LLM
      -> LLM streams an answer with [n] citations
      -> citation check: drop citations to sources that don't exist,
         flag answers that make claims without citing anything
      -> log timings / tokens / cost, store in cache

`ask_stream` yields small dict events so the API can forward them as SSE
and the CLI/eval can consume the same generator.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from studyrag.config import Settings
from studyrag.generation.llm import LLM, make_llm
from studyrag.generation.prompts import NOT_FOUND, build_messages
from studyrag.ingest.chunker import chunk_blocks
from studyrag.ingest.parser import parse_file
from studyrag.models import Citation, Hit, Timings
from studyrag.retrieval.embeddings import make_embedder
from studyrag.retrieval.index import Index, SearchConfig
from studyrag.retrieval.rerank import make_reranker
from studyrag.storage import Store

log = logging.getLogger(__name__)

CITE = re.compile(r"\[(\d+)\]")
REFUSAL_TEXT = (
    "I couldn't find this in your notes or past papers, so I'd rather not guess. "
    "Try rephrasing, or upload the chapter that covers it."
)
SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


class Engine:
    def __init__(self, settings: Settings, llm: LLM | None = None):
        self.s = settings
        self.embedder = make_embedder(settings.embedder, settings.embed_model)
        self.reranker = make_reranker(settings.reranker, settings.rerank_model)
        self.index = Index.load(settings.index_dir, self.embedder)
        self.store = Store(settings.db_path)
        self._llm = llm
        self._write_lock = threading.Lock()

    @property
    def llm(self) -> LLM:
        # created lazily so you can ingest / run retrieval evals without an API key
        if self._llm is None:
            self._llm = make_llm(self.s)
        return self._llm

    # ------------------------------------------------------------ ingestion

    def ingest_path(self, path: Path) -> list[dict]:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
        report = []
        all_chunks = []
        for f in files:
            t0 = time.perf_counter()
            blocks = parse_file(f, ocr=self.s.ocr_enabled, ocr_lang=self.s.ocr_lang)
            chunks = chunk_blocks(blocks, f.name, self.s.chunk_tokens, self.s.chunk_overlap_sentences)
            all_chunks += chunks
            report.append({
                "file": f.name,
                "doc_type": chunks[0].doc_type if chunks else "?",
                "chunks": len(chunks),
                "tables": sum(c.kind == "table" for c in chunks),
                "headings": sum(b.kind == "heading" for b in blocks),
                "ms": round((time.perf_counter() - t0) * 1000),
            })
        with self._write_lock:
            self.index.add(all_chunks)
            self.index.save(self.s.index_dir)
        return report

    def remove_source(self, source: str) -> int:
        with self._write_lock:
            n = self.index.remove_source(source)
            self.index.save(self.s.index_dir)
        return n

    # ------------------------------------------------------------ retrieval

    def retrieve(self, question: str, doc_type: str | None = None, mode: str = "hybrid",
                 rerank: bool = True, timings: Timings | None = None) -> list[Hit]:
        cfg = SearchConfig(self.s.bm25_k, self.s.vector_k, self.s.rrf_k, mode)
        t0 = time.perf_counter()
        hits = self.index.search(question, cfg, doc_type)
        t1 = time.perf_counter()
        if rerank:
            hits = self.reranker.rerank(question, hits)
        t2 = time.perf_counter()
        if timings:
            timings.retrieve_ms = (t1 - t0) * 1000
            timings.rerank_ms = (t2 - t1) * 1000
        return hits[: self.s.final_k]

    # ------------------------------------------------------------ answering

    def ask(self, question: str, **kw) -> dict:
        """Non-streaming convenience wrapper, returns the final 'done' event."""
        final = {}
        for ev in self.ask_stream(question, **kw):
            if ev["type"] == "done":
                final = ev
        return final

    def ask_stream(self, question: str, doc_type: str | None = None, history: list[dict] | None = None,
                   use_cache: bool = True) -> Iterator[dict]:
        question = question.strip()
        t_start = time.perf_counter()
        timings = Timings()
        scope = f"{self.index.version}|{self.llm.name}|{doc_type or 'all'}"
        # follow-up questions depend on history, so only cache standalone questions
        cacheable = self.s.cache_enabled and use_cache and not history

        qvec = None
        if cacheable:
            qvec = self.embedder.embed_query(question)
            hit = self.store.cache_get(question, scope, self.s.cache_ttl_s, qvec, self.s.semantic_cache_threshold)
            if hit:
                timings.total_ms = (time.perf_counter() - t_start) * 1000
                hit.update(timings=_t(timings), cached=True)
                yield {"type": "sources", "citations": hit["citations"]}
                yield {"type": "token", "text": hit["answer"]}
                yield hit
                self._log(question, hit, timings, cached=True)
                return

        hits = self.retrieve(question, doc_type, timings=timings)
        top_score = hits[0].rerank_score if hits else 0.0
        citations = [_citation(n, h) for n, h in enumerate(hits, 1)]
        yield {"type": "sources", "citations": [c.__dict__ for c in citations]}

        # evidence gate: if even the best passage barely matches, the LLM would only be guessing
        if not hits or (top_score or 0) < self.s.min_evidence_score:
            done = self._done(REFUSAL_TEXT, [], refused=True, confidence="none", top_score=top_score,
                              timings=timings, t_start=t_start, reason="weak retrieval evidence")
            yield {"type": "token", "text": REFUSAL_TEXT}
            yield done
            self._log(question, done, timings)
            return

        messages = build_messages(question, hits, history)
        pieces: list[str] = []
        t_llm = time.perf_counter()
        error = None
        holding = True  # don't show the user the raw NOT FOUND marker while it streams in
        try:
            for piece in self.llm.stream(messages):
                if not pieces:
                    timings.ttft_ms = (time.perf_counter() - t_llm) * 1000
                pieces.append(piece)
                if not holding:
                    yield {"type": "token", "text": piece}
                    continue
                head = "".join(pieces).lstrip().upper()
                if NOT_FOUND.startswith(head) or head.startswith(NOT_FOUND):
                    continue
                holding = False
                yield {"type": "token", "text": "".join(pieces)}
        except Exception as e:  # network, rate limit, bad key...
            log.exception("LLM call failed")
            error = str(e)
        timings.llm_ms = (time.perf_counter() - t_llm) * 1000

        answer = "".join(pieces).strip()
        if error and not answer:
            done = self._done("", [], refused=False, confidence="none", top_score=top_score,
                              timings=timings, t_start=t_start, error=error)
            yield done
            self._log(question, done, timings, error=error)
            return

        if NOT_FOUND in answer.upper() and len(answer) < 80:
            done = self._done(REFUSAL_TEXT, [], refused=True, confidence="none", top_score=top_score,
                              timings=timings, t_start=t_start, reason="model said the sources don't cover it")
            yield {"type": "token", "text": REFUSAL_TEXT, "replace": True}
            yield done
            self._log(question, done, timings)
            return

        answer, used, uncited_ratio = check_citations(answer, len(hits))
        confidence = _confidence(top_score, uncited_ratio)
        done = self._done(answer, [citations[n - 1] for n in used], refused=False, confidence=confidence,
                          top_score=top_score, timings=timings, t_start=t_start, error=error,
                          all_citations=citations)
        yield done
        self._log(question, done, timings, error=error)
        if cacheable and not error:
            self.store.cache_put(question, scope, done, qvec)

    # ------------------------------------------------------------ helpers

    def _done(self, answer, used, *, refused, confidence, top_score, timings, t_start,
              reason=None, error=None, all_citations=None) -> dict:
        timings.total_ms = (time.perf_counter() - t_start) * 1000
        usage = self.llm.last_usage if not (refused and reason == "weak retrieval evidence") else None
        p_tok = usage.prompt_tokens if usage else 0
        c_tok = usage.completion_tokens if usage else 0
        cost = (p_tok * self.s.price_in_per_m + c_tok * self.s.price_out_per_m) / 1_000_000
        return {
            "type": "done",
            "answer": answer,
            "refused": refused,
            "refusal_reason": reason,
            "confidence": confidence,
            "top_evidence_score": round(top_score or 0, 3),
            "used_citations": [c.__dict__ for c in used],
            "citations": [c.__dict__ for c in (all_citations or [])],
            "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok,
                      "estimated": bool(usage and usage.estimated)},
            "cost_usd": round(cost, 6),
            "model": self.llm.name,
            "timings": _t(timings),
            "cached": False,
            "error": error,
        }

    def _log(self, question, done, timings, cached=False, error=None):
        try:
            self.store.log_request({
                "question": question[:500],
                "model": done.get("model"),
                "cached": int(cached),
                "refused": int(done.get("refused", False)),
                "confidence": done.get("confidence"),
                "n_sources": len(done.get("used_citations") or []),
                "retrieve_ms": None if cached else timings.retrieve_ms,
                "rerank_ms": None if cached else timings.rerank_ms,
                "ttft_ms": None if cached else timings.ttft_ms or None,
                "llm_ms": None if cached else timings.llm_ms or None,
                "total_ms": timings.total_ms,
                "prompt_tokens": 0 if cached else done["usage"]["prompt_tokens"],
                "completion_tokens": 0 if cached else done["usage"]["completion_tokens"],
                "cost_usd": 0 if cached else done.get("cost_usd", 0),
                "error": error,
            })
        except Exception:
            log.exception("couldn't write request log")  # never fail a request over telemetry


def check_citations(answer: str, n_sources: int) -> tuple[str, list[int], float]:
    """Remove citations to sources that don't exist (models do invent [7] when
    there are 5 sources), and measure how many factual sentences cite nothing."""
    def keep(m):
        n = int(m.group(1))
        return m.group(0) if 1 <= n <= n_sources else ""

    cleaned = CITE.sub(keep, answer)
    used = sorted({int(n) for n in CITE.findall(cleaned)})

    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if len(s.split()) >= 6]
    uncited = [s for s in sentences if not CITE.search(s)]
    ratio = len(uncited) / len(sentences) if sentences else 0.0
    return cleaned.strip(), used, ratio


def _confidence(top_score: float, uncited_ratio: float) -> str:
    if top_score >= 0.6 and uncited_ratio <= 0.2:
        return "high"
    if top_score >= 0.3 and uncited_ratio <= 0.5:
        return "medium"
    return "low"


def _citation(n: int, h: Hit) -> Citation:
    c = h.chunk
    snippet = c.text if len(c.text) <= 320 else c.text[:320].rsplit(" ", 1)[0] + "…"
    return Citation(n=n, source=c.source, pages=c.page_label(), section=c.section, snippet=snippet)


def _t(t: Timings) -> dict:
    return {k: round(v, 1) for k, v in t.__dict__.items() if isinstance(v, float)}

"""SQLite-backed answer cache and request log.

One file, no server. The cache has two levels:
  * exact: same normalised question, same filters, same index version
  * semantic: a previous question whose embedding is >= 0.95 cosine similar
    ("what is a deadlock" vs "what's a deadlock?")
Both are invalidated automatically when the index changes, because the
index version is part of the key.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import statistics
import threading
import time
from pathlib import Path

import numpy as np

SCHEMA = """
create table if not exists answers (
    key        text primary key,
    scope      text not null,       -- index version + model + filter
    question   text not null,
    embedding  blob,
    payload    text not null,
    created_at real not null
);
create index if not exists answers_scope on answers(scope);

create table if not exists requests (
    id                integer primary key autoincrement,
    ts                real not null,
    question          text,
    model             text,
    cached            integer,
    refused           integer,
    confidence        text,
    n_sources         integer,
    retrieve_ms       real,
    rerank_ms         real,
    ttft_ms           real,
    llm_ms            real,
    total_ms          real,
    prompt_tokens     integer,
    completion_tokens integer,
    cost_usd          real,
    error             text
);
"""


def normalise(q: str) -> str:
    q = q.lower().strip()
    q = re.sub(r"[^\w\s]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # FastAPI runs sync endpoints in a threadpool, hence the lock
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    # ------------------------------------------------------------ cache

    def cache_get(self, question: str, scope: str, ttl_s: int, qvec: np.ndarray | None = None,
                  threshold: float = 0.95) -> dict | None:
        key = self._key(question, scope)
        cutoff = time.time() - ttl_s
        with self.lock:
            row = self.db.execute(
                "select payload from answers where key=? and created_at>=?", (key, cutoff)
            ).fetchone()
            if row:
                return {**json.loads(row[0]), "cache": "exact"}
            if qvec is None:
                return None
            rows = self.db.execute(
                "select embedding, payload from answers where scope=? and created_at>=? and embedding is not null",
                (scope, cutoff),
            ).fetchall()
        best, best_sim = None, threshold
        for blob, payload in rows:
            v = np.frombuffer(blob, dtype=np.float32)
            if v.shape != qvec.shape:
                continue
            sim = float(v @ qvec)
            if sim >= best_sim:
                best, best_sim = payload, sim
        if best:
            return {**json.loads(best), "cache": f"semantic ({best_sim:.2f})"}
        return None

    def cache_put(self, question: str, scope: str, payload: dict, qvec: np.ndarray | None = None) -> None:
        blob = qvec.astype(np.float32).tobytes() if qvec is not None else None
        with self.lock:
            self.db.execute(
                "insert or replace into answers values (?,?,?,?,?,?)",
                (self._key(question, scope), scope, question, blob, json.dumps(payload), time.time()),
            )
            self.db.commit()

    def cache_clear(self) -> int:
        with self.lock:
            n = self.db.execute("delete from answers").rowcount
            self.db.commit()
        return n

    @staticmethod
    def _key(question: str, scope: str) -> str:
        return hashlib.sha256(f"{scope}|{normalise(question)}".encode()).hexdigest()

    # ------------------------------------------------------------ request log

    def log_request(self, row: dict) -> None:
        cols = [
            "question", "model", "cached", "refused", "confidence", "n_sources", "retrieve_ms",
            "rerank_ms", "ttft_ms", "llm_ms", "total_ms", "prompt_tokens", "completion_tokens",
            "cost_usd", "error",
        ]
        with self.lock:
            self.db.execute(
                f"insert into requests (ts, {', '.join(cols)}) values (?{', ?' * len(cols)})",
                [time.time()] + [row.get(c) for c in cols],
            )
            self.db.commit()

    def recent(self, limit: int = 50) -> list[dict]:
        with self.lock:
            cur = self.db.execute("select * from requests order by id desc limit ?", (limit,))
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]

    def summary(self, since_s: float = 7 * 24 * 3600) -> dict:
        with self.lock:
            rows = self.db.execute(
                "select cached, refused, total_ms, ttft_ms, retrieve_ms, rerank_ms, llm_ms, "
                "prompt_tokens, completion_tokens, cost_usd, error from requests where ts>=?",
                (time.time() - since_s,),
            ).fetchall()
        if not rows:
            return {"requests": 0}

        def pct(values, p):
            values = sorted(v for v in values if v is not None)
            if not values:
                return None
            return round(values[min(len(values) - 1, int(p * len(values)))], 1)

        fresh = [r for r in rows if not r[0]]  # latency numbers only mean something for non-cached calls
        return {
            "requests": len(rows),
            "cache_hit_rate": round(sum(r[0] for r in rows) / len(rows), 3),
            "refusal_rate": round(sum(r[1] for r in rows) / len(rows), 3),
            "errors": sum(1 for r in rows if r[10]),
            "latency_ms": {
                "p50": pct([r[2] for r in fresh], 0.5),
                "p95": pct([r[2] for r in fresh], 0.95),
                "ttft_p50": pct([r[3] for r in fresh], 0.5),
            },
            "stage_ms_avg": {
                "retrieve": _avg(r[4] for r in fresh),
                "rerank": _avg(r[5] for r in fresh),
                "llm": _avg(r[6] for r in fresh),
            },
            "tokens": {
                "prompt": sum(r[7] or 0 for r in rows),
                "completion": sum(r[8] or 0 for r in rows),
            },
            "cost_usd": round(sum(r[9] or 0 for r in rows), 5),
        }


def _avg(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 1) if values else None

"""Offline evaluation against a fixed test set.

Two layers, because "the answer was wrong" has two very different causes:

  retrieval   did the right passage even reach the model?
              hit@k, recall@k, MRR, compared across bm25 / vector / hybrid /
              hybrid+rerank so every retrieval change is an A/B test
  generation  given the passages, was the answer right and grounded?
              correctness, faithfulness, citation accuracy, and whether it
              refuses the questions it should refuse (and only those)

Relevance is judged by evidence phrases rather than page numbers, so the
labels survive re-chunking and layout changes. A retrieved chunk counts as
relevant if it contains one of the question's evidence phrases.

Faithfulness and correctness have a cheap lexical version that always runs,
and an LLM-as-judge version (--judge) that's closer to what RAGAS does.
`--export-ragas` writes the run in RAGAS's dataset format if you want the
real thing; see scripts/ragas-check.py.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from studyrag.engine import Engine
from studyrag.generation.llm import LLM
from studyrag.retrieval.lexical import tokenize

MODES = [
    ("bm25", "bm25", False),
    ("vector", "vector", False),
    ("hybrid", "hybrid", False),
    ("hybrid+rerank", "hybrid", True),
]


@dataclass
class Case:
    id: str
    question: str
    answer: str = ""
    evidence: list[str] = field(default_factory=list)
    answerable: bool = True
    doc_type: str | None = None


def load_testset(path: Path) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            cases.append(Case(**json.loads(line)))
    return cases


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def is_relevant(text: str, evidence: list[str]) -> bool:
    t = norm(text)
    return any(norm(e) in t for e in evidence)


# ---------------------------------------------------------------- retrieval


def eval_retrieval(engine: Engine, cases: list[Case], k: int = 5) -> dict:
    answerable = [c for c in cases if c.answerable and c.evidence]
    results = {}
    for label, mode, rerank in MODES:
        if rerank and engine.reranker.name == "none":
            continue
        hits_at_k, recalls, rrs, lat = [], [], [], []
        for c in answerable:
            t0 = time.perf_counter()
            hits = engine.retrieve(c.question, c.doc_type, mode=mode, rerank=rerank)[:k]
            lat.append((time.perf_counter() - t0) * 1000)
            texts = [h.chunk.text for h in hits]
            rel = [is_relevant(t, c.evidence) for t in texts]
            hits_at_k.append(any(rel))
            rrs.append(next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0))
            covered = sum(any(norm(e) in norm(t) for t in texts) for e in c.evidence)
            recalls.append(covered / len(c.evidence))
        results[label] = {
            f"hit@{k}": round(statistics.mean(hits_at_k), 3),
            f"recall@{k}": round(statistics.mean(recalls), 3),
            "mrr": round(statistics.mean(rrs), 3),
            "ms_avg": round(statistics.mean(lat), 1),
        }
    return results


# ---------------------------------------------------------------- generation


def token_f1(pred: str, ref: str) -> float:
    p, r = tokenize(pred), tokenize(ref)
    if not p or not r:
        return 0.0
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def lexical_faithfulness(answer: str, contexts: list[str]) -> float:
    """Share of answer sentences whose content words mostly (>=60%) appear in
    the retrieved context. Crude, but it catches invented facts surprisingly often."""
    ctx = set(tokenize(" ".join(contexts)))
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", re.sub(r"\[\d+\]", "", answer)) if len(tokenize(s)) >= 3]
    if not sents:
        return 1.0
    ok = 0
    for s in sents:
        words = set(tokenize(s))
        ok += len(words & ctx) / len(words) >= 0.6
    return ok / len(sents)


JUDGE_PROMPT = """You are grading an answer produced by a retrieval-augmented study assistant.

Context passages:
{context}

Question: {question}
Reference answer: {reference}
Assistant answer: {answer}

Do two things:
1. Break the assistant answer into individual factual claims. For each, decide if it is directly supported by the context passages.
2. Judge whether the assistant answer is correct and complete compared to the reference (0 = wrong, 0.5 = partly, 1 = fully).

Reply with JSON only: {{"claims": <int>, "supported": <int>, "correctness": <float>}}"""


def llm_judge(judge: LLM, question: str, reference: str, answer: str, contexts: list[str]) -> dict | None:
    prompt = JUDGE_PROMPT.format(
        context="\n---\n".join(contexts)[:6000], question=question, reference=reference, answer=answer
    )
    try:
        raw = "".join(judge.stream([{"role": "user", "content": prompt}]))
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        claims = max(1, int(data.get("claims", 1)))
        return {
            "faithfulness": min(1.0, int(data.get("supported", 0)) / claims),
            "correctness": float(data.get("correctness", 0)),
        }
    except Exception:
        return None


def eval_generation(engine: Engine, cases: list[Case], judge: LLM | None = None) -> tuple[dict, list[dict]]:
    rows = []
    for c in cases:
        hits = engine.retrieve(c.question, c.doc_type)
        contexts = [h.chunk.text for h in hits]
        out = engine.ask(c.question, doc_type=c.doc_type, use_cache=False)
        answer = out.get("answer", "")
        refused = bool(out.get("refused"))
        row = {
            "id": c.id,
            "question": c.question,
            "answerable": c.answerable,
            "refused": refused,
            "answer": answer,
            "reference": c.answer,
            "contexts": contexts,
            "confidence": out.get("confidence"),
            "latency_ms": out.get("timings", {}).get("total_ms"),
            "cost_usd": out.get("cost_usd", 0),
        }
        if c.answerable and not refused:
            row["correctness"] = token_f1(answer, c.answer)
            row["faithfulness"] = lexical_faithfulness(answer, contexts)
            used = out.get("used_citations") or []
            if used:
                cited = [contexts[u["n"] - 1] for u in used if u["n"] <= len(contexts)]
                row["citation_ok"] = any(is_relevant(t, c.evidence) for t in cited)
            else:
                row["citation_ok"] = False
            if judge:
                j = llm_judge(judge, c.question, c.answer, answer, contexts)
                if j:
                    row["judge_faithfulness"] = j["faithfulness"]
                    row["judge_correctness"] = j["correctness"]
        rows.append(row)

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["refused"]]

    def m(key, rs=answered):
        vals = [r[key] for r in rs if key in r]
        return round(statistics.mean(vals), 3) if vals else None

    summary = {
        "cases": len(rows),
        "answer_rate": round(len(answered) / len(ans), 3) if ans else None,
        "correctness_f1": m("correctness"),
        "faithfulness_lexical": m("faithfulness"),
        "citation_accuracy": m("citation_ok"),
        "refusal_recall": round(sum(r["refused"] for r in unans) / len(unans), 3) if unans else None,
        "false_refusal_rate": round(sum(r["refused"] for r in ans) / len(ans), 3) if ans else None,
        "latency_ms_p50": _p50([r["latency_ms"] for r in rows]),
        "cost_usd_total": round(sum(r["cost_usd"] or 0 for r in rows), 5),
    }
    if judge:
        summary["faithfulness_judge"] = m("judge_faithfulness")
        summary["correctness_judge"] = m("judge_correctness")
    return summary, rows


def _p50(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 1) if values else None


# ---------------------------------------------------------------- report


def write_report(out_dir: Path, meta: dict, retrieval: dict, generation: dict | None, rows: list[dict] | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"run-{stamp}.json").write_text(
        json.dumps({"meta": meta, "retrieval": retrieval, "generation": generation, "rows": rows}, indent=2)
    )

    lines = [f"# Eval run {stamp}", ""]
    lines += [f"- **{k}**: {v}" for k, v in meta.items()]
    lines += ["", "## Retrieval", ""]
    if retrieval:
        cols = list(next(iter(retrieval.values())).keys())
        lines.append("| mode | " + " | ".join(cols) + " |")
        lines.append("|---|" + "---|" * len(cols))
        for mode, vals in retrieval.items():
            lines.append(f"| {mode} | " + " | ".join(str(vals[c]) for c in cols) + " |")
    if generation:
        lines += ["", "## Generation", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in generation.items()]
    if rows:
        bad = [
            r
            for r in rows
            if (r["answerable"] and r["refused"])
            or (not r["answerable"] and not r["refused"])
            or r.get("citation_ok") is False
        ]
        if bad:
            lines += ["", "## Cases worth looking at", ""]
            for r in bad:
                why = (
                    "refused an answerable question"
                    if r["answerable"] and r["refused"]
                    else "answered an unanswerable question"
                    if not r["answerable"]
                    else "cited a passage without the evidence"
                )
                lines.append(f"- `{r['id']}` {r['question']} ({why})")
    path = out_dir / f"run-{stamp}.md"
    path.write_text("\n".join(lines) + "\n")
    (out_dir / "latest.md").write_text("\n".join(lines) + "\n")
    return path


def export_ragas(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            if r["answerable"] and not r["refused"]:
                f.write(
                    json.dumps(
                        {
                            "user_input": r["question"],
                            "retrieved_contexts": r["contexts"],
                            "response": r["answer"],
                            "reference": r["reference"],
                        }
                    )
                    + "\n"
                )

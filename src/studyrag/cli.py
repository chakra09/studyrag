"""Command line entry point.

    studyrag ingest data/sample          index a folder (or a single file)
    studyrag ask "what is a deadlock?"   one question, streamed to the terminal
    studyrag eval                        run the test set, write eval/reports/latest.md
    studyrag serve                       start the API + web UI on :8000
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from studyrag.config import get_settings


def cmd_ingest(args):
    from studyrag.engine import Engine

    s = get_settings()
    if args.rebuild and s.index_dir.exists():
        shutil.rmtree(s.index_dir)
    engine = Engine(s)
    report = engine.ingest_path(Path(args.path))
    for r in report:
        print(f"  {r['file']:<34} {r['doc_type']:<6} {r['chunks']:>4} chunks  {r['tables']:>2} tables  "
              f"{r['headings']:>3} headings  {r['ms']} ms")
    print(f"index now has {len(engine.index.chunks)} chunks -> {s.index_dir}")


def cmd_ask(args):
    from studyrag.engine import Engine

    engine = Engine(get_settings())
    final = None
    for ev in engine.ask_stream(args.question, doc_type=args.only, use_cache=not args.no_cache):
        if ev["type"] == "token":
            if ev.get("replace"):
                print()
            print(ev["text"], end="", flush=True)
        elif ev["type"] == "done":
            final = ev
    print("\n")
    if not final:
        return
    if final.get("error"):
        print(f"error: {final['error']}", file=sys.stderr)
    for c in final["used_citations"]:
        print(f"  [{c['n']}] {c['source']} {c['pages']}  {c['section']}")
    t = final["timings"]
    print(f"\n  confidence={final['confidence']}  evidence={final['top_evidence_score']}  "
          f"total={t.get('total_ms')}ms  ttft={t.get('ttft_ms')}ms  cached={final['cached']}  "
          f"tokens={final['usage']['prompt_tokens']}+{final['usage']['completion_tokens']}")


def cmd_eval(args):
    from studyrag.engine import Engine
    from studyrag.evaluation import evaluate as ev

    s = get_settings()
    engine = Engine(s)
    if not engine.index.chunks:
        sys.exit("index is empty, run `studyrag ingest data/sample` first")
    cases = ev.load_testset(Path(args.testset))
    print(f"{len(cases)} cases, {len(engine.index.chunks)} chunks indexed")

    retrieval = ev.eval_retrieval(engine, cases, k=s.final_k)
    for mode, vals in retrieval.items():
        print(f"  {mode:<14} " + "  ".join(f"{k}={v}" for k, v in vals.items()))

    generation, rows = None, None
    if not args.retrieval_only:
        judge = engine.llm if args.judge else None
        generation, rows = ev.eval_generation(engine, cases, judge)
        print("  " + "  ".join(f"{k}={v}" for k, v in generation.items()))
        if args.export_ragas:
            ev.export_ragas(rows, Path(args.export_ragas))
            print(f"ragas dataset -> {args.export_ragas}")

    meta = {"embedder": engine.embedder.name, "reranker": engine.reranker.name,
            "llm": engine.llm.name if not args.retrieval_only else "-", "chunks": len(engine.index.chunks),
            "cases": len(cases)}
    path = ev.write_report(Path(args.out), meta, retrieval, generation, rows)
    print(f"report -> {path}")

    # regression gate for CI: fail the build if retrieval quality drops
    if args.min_hit is not None:
        best = retrieval.get("hybrid+rerank") or retrieval.get("hybrid")
        key = f"hit@{s.final_k}"
        if best[key] < args.min_hit:
            sys.exit(f"{key} {best[key]} is below the gate of {args.min_hit}")


def cmd_serve(args):
    import uvicorn

    uvicorn.run("studyrag.api.app:app", host=args.host, port=args.port, reload=args.reload)


def cmd_stats(args):
    from studyrag.storage import Store

    print(json.dumps(Store(get_settings().db_path).summary(), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="studyrag", description="Ask questions about your syllabus.")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ingest", help="parse and index PDFs / notes")
    a.add_argument("path")
    a.add_argument("--rebuild", action="store_true", help="throw away the current index first")
    a.set_defaults(fn=cmd_ingest)

    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    a.add_argument("--only", choices=["notes", "exam"], help="search only notes or only past papers")
    a.add_argument("--no-cache", action="store_true")
    a.set_defaults(fn=cmd_ask)

    a = sub.add_parser("eval", help="run the evaluation suite")
    a.add_argument("--testset", default="eval/testset.jsonl")
    a.add_argument("--out", default="eval/reports")
    a.add_argument("--retrieval-only", action="store_true", help="skip the LLM, just score retrieval")
    a.add_argument("--judge", action="store_true", help="also score with the LLM as a judge")
    a.add_argument("--export-ragas", metavar="FILE", help="write a RAGAS-format jsonl of the run")
    a.add_argument("--min-hit", type=float, help="exit non-zero if hit@k is below this")
    a.set_defaults(fn=cmd_eval)

    a = sub.add_parser("serve", help="run the API and web UI")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--reload", action="store_true")
    a.set_defaults(fn=cmd_serve)

    a = sub.add_parser("stats", help="print usage / latency / cost numbers")
    a.set_defaults(fn=cmd_stats)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()

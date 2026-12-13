"""HTTP API.

    GET  /                 the web UI
    GET  /health
    GET  /documents        what's indexed
    POST /documents        upload PDFs / notes (multipart)
    DELETE /documents/{name}
    POST /ask              question -> answer (SSE stream by default)
    GET  /stats            cost / latency / cache numbers for the dashboard
    GET  /stats/recent     last N requests
    POST /cache/clear
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from studyrag.config import get_settings
from studyrag.engine import SUPPORTED, Engine

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parents[3] / "web"
MAX_UPLOAD_MB = 40

app = FastAPI(title="StudyRAG", version="0.3.0")
_engine: Engine | None = None


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine(get_settings())
    return _engine


class Turn(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    doc_type: str | None = Field(default=None, pattern="^(notes|exam)$")
    history: list[Turn] = []
    stream: bool = True
    use_cache: bool = True


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health():
    e = engine()
    llm = e.s.llm_provider if e.s.llm_provider == "extractive" else f"{e.s.llm_provider}/{e.s.llm_model}"
    return {"ok": True, "chunks": len(e.index.chunks), "embedder": e.embedder.name,
            "reranker": e.reranker.name, "llm": llm}


@app.get("/documents")
def documents():
    return engine().index.sources()


@app.post("/documents")
def upload(files: list[UploadFile] = File(...)):
    e = engine()
    with tempfile.TemporaryDirectory() as tmp:
        saved = []
        for f in files:
            name = Path(f.filename or "upload").name  # strip any path the client sent
            if Path(name).suffix.lower() not in SUPPORTED:
                raise HTTPException(400, f"{name}: only PDF, markdown and txt files are supported")
            dest = Path(tmp) / name
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out, length=1024 * 1024)
            if dest.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
                raise HTTPException(413, f"{name} is bigger than {MAX_UPLOAD_MB} MB")
            saved.append(dest)
        # keep a copy of the originals so the index can be rebuilt later
        uploads = e.s.data_dir / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        report = []
        for p in saved:
            shutil.copy(p, uploads / p.name)
            report += e.ingest_path(p)
    return {"ingested": report, "total_chunks": len(e.index.chunks)}


@app.delete("/documents/{name}")
def delete_document(name: str):
    n = engine().remove_source(name)
    if not n:
        raise HTTPException(404, "no such document")
    return {"removed_chunks": n}


@app.post("/ask")
def ask(req: AskRequest):
    e = engine()
    if not e.index.chunks:
        raise HTTPException(409, "nothing indexed yet, upload some notes first")
    history = [t.model_dump() for t in req.history]

    if not req.stream:
        return e.ask(req.question, doc_type=req.doc_type, history=history, use_cache=req.use_cache)

    def sse():
        try:
            for ev in e.ask_stream(req.question, doc_type=req.doc_type, history=history, use_cache=req.use_cache):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as ex:
            log.exception("ask failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(ex)})}\n\n"

    # X-Accel-Buffering stops nginx from buffering the stream if you put one in front
    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/stats")
def stats(days: float = 7):
    return engine().store.summary(since_s=days * 24 * 3600)


@app.get("/stats/recent")
def recent(limit: int = 50):
    return engine().store.recent(min(limit, 500))


@app.post("/cache/clear")
def clear_cache():
    return {"cleared": engine().store.cache_clear()}

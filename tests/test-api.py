import json

import pytest
from fastapi.testclient import TestClient

from studyrag.api import app as api


@pytest.fixture
def client(engine, monkeypatch):
    monkeypatch.setattr(api, "_engine", engine)
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health").json()
    assert r["ok"] and r["chunks"] > 0


def test_ask_streams_sources_tokens_done(client):
    with client.stream("POST", "/ask", json={"question": "What is the convoy effect?"}) as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]
    types = [e["type"] for e in events]
    assert types[0] == "sources" and types[-1] == "done" and "token" in types
    assert events[-1]["used_citations"]


def test_ask_without_stream(client):
    r = client.post("/ask", json={"question": "What is a race condition?", "stream": False})
    assert r.status_code == 200 and r.json()["answer"]


def test_upload_and_delete(client, tmp_path):
    f = tmp_path / "dbms-notes.md"
    f.write_text("# Normalisation\n\nThird normal form removes transitive dependencies from a relation.\n")
    with open(f, "rb") as fh:
        r = client.post("/documents", files=[("files", ("dbms-notes.md", fh, "text/markdown"))])
    assert r.status_code == 200
    assert any(d["source"] == "dbms-notes.md" for d in client.get("/documents").json())
    assert client.delete("/documents/dbms-notes.md").status_code == 200


def test_rejects_unknown_file_types(client):
    r = client.post("/documents", files=[("files", ("evil.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 400


def test_stats(client):
    client.post("/ask", json={"question": "What is paging?", "stream": False})
    assert client.get("/stats").json()["requests"] >= 1

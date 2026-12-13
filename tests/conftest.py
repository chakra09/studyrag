import runpy
from pathlib import Path

import pytest

from studyrag.config import Settings
from studyrag.engine import Engine

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "sample"


@pytest.fixture(scope="session")
def samples() -> Path:
    if not (SAMPLES / "os-unit-notes.pdf").exists():
        runpy.run_path(str(ROOT / "scripts" / "make-samples.py"), run_name="__main__")
    return SAMPLES


@pytest.fixture
def settings(tmp_path) -> Settings:
    # everything offline: no model downloads, no API key
    return Settings(
        embedder="hash",
        reranker="lexical",
        llm_provider="extractive",
        data_dir=tmp_path,
        index_dir=tmp_path / "index",
        db_path=tmp_path / "db.sqlite",
        min_evidence_score=0.3,
    )


@pytest.fixture
def engine(settings, samples) -> Engine:
    e = Engine(settings)
    e.ingest_path(samples)
    return e

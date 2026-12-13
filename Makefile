# shortcuts for the usual commands. run `make install` once first.

PY ?= python3

# offline settings: no model download, no API key
FAST = STUDYRAG_EMBEDDER=hash STUDYRAG_RERANKER=lexical STUDYRAG_LLM_PROVIDER=extractive STUDYRAG_INDEX_DIR=data/index-fast

.PHONY: install samples ingest serve eval eval-fast test lint docker

install:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[ml,dev]"

samples:
	$(PY) scripts/make-samples.py

ingest:
	studyrag ingest data/sample

serve:
	studyrag serve

eval:
	studyrag eval

# quick eval for CI: rebuilds a separate index so the real one is left alone
eval-fast:
	$(FAST) studyrag ingest data/sample --rebuild
	$(FAST) studyrag eval --min-hit 0.85

test:
	pytest -q

lint:
	ruff check src tests

docker:
	docker build -t studyrag .

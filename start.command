#!/bin/bash
# double-click this file in Finder to start StudyRAG.
# it works from any folder, sets things up the first time, and opens the browser.

cd "$(dirname "$0")" || exit 1

if [ ! -x .venv/bin/studyrag ]; then
    echo "first run: installing, this takes a few minutes"
    python3 -m venv .venv || { echo "python3 not found, install it from python.org"; read -r; exit 1; }
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -e ".[ml,dev]" || { echo "install failed, see the error above"; read -r; exit 1; }
fi

if [ ! -f .env ]; then
    sed 's/^STUDYRAG_LLM_PROVIDER=groq$/STUDYRAG_LLM_PROVIDER=extractive/' .env.example > .env
fi

source .venv/bin/activate

if [ ! -d data/index ]; then
    studyrag ingest data/sample
fi

# open the browser once the server answers
(for i in $(seq 1 60); do
    curl -sf http://127.0.0.1:8000/health >/dev/null && open http://127.0.0.1:8000 && break
    sleep 1
done) &

echo "StudyRAG is starting at http://127.0.0.1:8000 (close this window to stop it)"
studyrag serve

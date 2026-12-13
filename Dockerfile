FROM python:3.12-slim

# tesseract is only needed for scanned pages; drop it if your PDFs all have text
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY web ./web
COPY eval ./eval
COPY data/sample ./data/sample

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf \
    STUDYRAG_INDEX_DIR=/app/data/index \
    TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata

# bake the models into the image so the first request isn't a 200 MB download
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# index the sample notes on first start if there's no index yet, then serve
CMD ["sh", "-c", "[ -f \"$STUDYRAG_INDEX_DIR/manifest.json\" ] || python -m studyrag ingest data/sample; uvicorn studyrag.api.app:app --host 0.0.0.0 --port 8000"]

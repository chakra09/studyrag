# StudyRAG

Ask questions about your own course notes and past exam papers, and get answers that point to the exact page they came from. If the notes don't cover something, it says so instead of making it up.

I built this because the usual "chat with your PDF" demos fall apart on real study material: lecture notes have tables, scanned pages from a friend's phone, and past papers where the useful unit is a single question, not 500 random characters. Most of the work here is in the boring parts around the LLM: parsing, retrieval, knowing when not to answer, and measuring all of it.

```
$ studyrag ask "how does the time quantum affect round robin?"

If the time quantum is very large, RR behaves like FCFS [1]. If it is very small,
the overhead of context switching becomes too high [1]. It also showed up as a
5-mark question in the 2079 paper [2].

  [1] os-unit-notes.pdf p. 2  Unit 2: CPU Scheduling > Round Robin (RR)
  [2] os-past-paper-2079.pdf p. 1  Group B: Short Answer Questions
```

## What it does

- **Reads documents properly.** Headings are detected from font sizes, so every chunk knows its section ("Deadlocks > Banker's Algorithm"). Tables are extracted as markdown and kept whole. Pages with no text layer get OCR'd with Tesseract. Past papers are split per question.
- **Hybrid search.** BM25 for exact terms students actually type (TLB, SJF, "2079 Q4") plus dense vectors (bge-small) for meaning, merged with reciprocal rank fusion, then reranked with a cross-encoder.
- **Cites everything, refuses when unsure.** If the best passage scores below a threshold, the LLM is never called. If the model says the sources don't cover it, the user gets a clear "not in your notes". Citations to sources that don't exist are stripped, and answers with uncited claims get a lower confidence label.
- **Measured, not vibes.** A fixed test set with retrieval metrics (hit@k, recall@k, MRR) for every retrieval mode side by side, plus answer correctness, faithfulness, citation accuracy and refusal accuracy. CI fails if retrieval quality drops.
- **Runs like a service.** FastAPI with streaming (SSE), exact and semantic answer caching, per-request timing for each stage, token and cost tracking, a small dashboard, Docker.
- **Any LLM.** Groq, Gemini, OpenRouter, OpenAI or a local Ollama model, switched with two env vars. There's also an offline "extractive" mode that answers by quoting the notes, for testing without any key.

## How it fits together

```mermaid
flowchart LR
    subgraph Ingest
      A[PDF / md / txt] --> B[parser<br/>headings, tables, OCR]
      B --> C[chunker<br/>section-aware, per-question]
      C --> D[(chunks.jsonl<br/>vectors.npy)]
    end
    subgraph Ask
      Q[question] --> K{cache?}
      K -- hit --> R[answer]
      K -- miss --> S1[BM25 top 20]
      K -- miss --> S2[vector top 20]
      S1 & S2 --> F[RRF fusion]
      F --> RR[cross-encoder rerank, top 5]
      RR --> G{evidence strong enough?}
      G -- no --> N[not in your notes]
      G -- yes --> L[LLM, streamed with citations]
      L --> V[citation check + confidence]
      V --> R
    end
    D -.-> S1 & S2
```

Code layout:

```
src/studyrag/
  ingest/parser.py        PDF + markdown parsing
  ingest/chunker.py       blocks -> chunks
  retrieval/lexical.py    BM25
  retrieval/embeddings.py bge + an offline hashing embedder
  retrieval/index.py      storage, hybrid search, RRF
  retrieval/rerank.py     cross-encoder / lexical / none
  generation/llm.py       OpenAI-compatible streaming client + offline extractive mode
  generation/prompts.py
  engine.py               the whole question -> answer path
  storage.py              SQLite cache + request log
  api/app.py              FastAPI
  evaluation/evaluate.py  metrics and reports
  cli.py
web/index.html            the UI (no build step, plain JS)
eval/testset.jsonl        the fixed test set
```

## Running it

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ml,dev]"
# or, for the exact versions it was tested with:
# pip install -r requirements.lock && pip install -e . --no-deps
cp .env.example .env          # put a Groq key in, or switch to ollama / extractive

python scripts/make-samples.py   # small OS course sample, only needed once
studyrag ingest data/sample
studyrag serve                   # http://127.0.0.1:8000
```

For scanned PDFs install Tesseract (`brew install tesseract` on macOS, `apt install tesseract-ocr` on Ubuntu). Without it, scanned pages are skipped with a warning.

With Docker:

```bash
cp .env.example .env
docker compose up --build
```

The image bakes in both models so the first question isn't a 200 MB download. `docker compose --profile local up` also starts Ollama if you'd rather not use an API key.

Free LLM options, roughly in order of how I'd try them: Groq (fast, generous free tier), Google AI Studio (Gemini), Ollama on your own machine (slower, fully offline).

## Evaluation

```bash
studyrag eval                       # retrieval + generation, writes eval/reports/latest.md
studyrag eval --retrieval-only      # no LLM calls, takes a second
studyrag eval --judge               # adds LLM-as-judge faithfulness / correctness
studyrag eval --export-ragas eval/reports/ragas.jsonl   # then scripts/ragas-check.py
```

The test set has 30 questions: 26 answerable from the sample notes and papers (including a table question, a worked-example question, two that need the OCR'd page, and two that only make sense against past papers), and 4 that the notes don't cover at all, to check the assistant refuses them.

Relevance is judged with evidence phrases instead of page numbers, so the labels don't break when chunking changes.

The numbers in `eval/reports/offline-baseline.md` come from the offline setup used in CI (hashing embedder, lexical reranker, extractive answers). They are a floor, not the real result. Run `studyrag eval` with the real models to get the proper numbers, and paste that table here:

| mode | hit@5 | recall@5 | MRR |
|---|---|---|---|
| BM25 only | | | |
| vectors only | | | |
| hybrid (RRF) | | | |
| hybrid + rerank | | | |

The sample corpus is small, so all modes do well on it. The comparison gets interesting with a full semester of notes, which is the next thing I want to add to the test set.

## API

| method | path | |
|---|---|---|
| POST | `/ask` | `{"question": "...", "doc_type": "notes" \| "exam" \| null, "history": [...]}`, streams SSE events `sources`, `token`, `done` |
| GET | `/documents` | what's indexed |
| POST | `/documents` | multipart upload, PDF / md / txt |
| DELETE | `/documents/{name}` | |
| GET | `/stats` | latency percentiles, cache hit rate, refusal rate, tokens, cost |
| GET | `/stats/recent` | per-request log |
| GET | `/health` | |

## Config

Everything is an env var with the `STUDYRAG_` prefix (see `.env.example` and `src/studyrag/config.py`). The ones worth knowing:

- `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`
- `EMBEDDER` (`bge` or `hash`), `RERANKER` (`cross-encoder`, `lexical`, `none`)
- `MIN_EVIDENCE_SCORE`: the refusal threshold. Higher = refuses more, hallucinates less.
- `PRICE_IN_PER_M`, `PRICE_OUT_PER_M`: only used for the cost numbers on the dashboard.

## Tests

```bash
pytest -q        # 31 tests, run fully offline
ruff check src tests
```

The tests cover parsing (headings, table placement, OCR, page-number noise), chunking, RRF, the refusal paths, citation cleanup, cache invalidation when new documents arrive, and the API including streaming.

## Design notes and trade-offs

See [docs/design.md](docs/design.md) for why things are the way they are: why a numpy matrix instead of a vector database, why RRF instead of score blending, how the refusal threshold was picked, and what I'd change at a larger scale.

## Limitations

- Heading detection is heuristic. Notes where headings are the same size as body text and not bold come out as one long section (still searchable, just with worse section labels).
- Handwritten notes don't OCR well with Tesseract.
- Follow-up questions use the last couple of turns as chat history but the retrieval itself doesn't rewrite the question, so "what about the second one?" can retrieve poorly.
- English only for now. Nepali notes would need a multilingual embedding model (bge-m3 is the obvious candidate) and the `nep` Tesseract pack.

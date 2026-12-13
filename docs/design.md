# Design notes

Things I had to decide while building this, and why. Mostly written so I remember, partly because these are the questions people ask about RAG projects.

## Parsing before anything else

The obvious approach, `page.get_text()` plus fixed 500-character chunks, breaks on real notes. A table comes out as one line of words with no structure, so a question like "which scheduling algorithms can starve?" gets mixed-up answers, and chunks get cut mid-section so they lose what they're about. Two changes deal with most of that before touching the retriever at all:

- Tables are found with PyMuPDF's table finder, written out as markdown and kept as a single chunk. Text inside a table's box is skipped so it isn't indexed twice. Tables are placed back in reading order by their y position, otherwise they all land at the top of the page and end up under the wrong heading.
- Headings come from font size. The most common size (by character count) is body text, anything at least 15% bigger is a heading, and the biggest three sizes become levels 1 to 3. Short bold lines count as a lower level. A chunk never crosses a heading, and the heading path is stored with it and embedded with it ("contextual chunk header"), so a chunk that just says "it has four conditions" still matches a question about deadlocks.

Past papers are chunked per question, because "what did 2079 ask about deadlocks" should return one question, not half of two.

Scanned pages are detected as "almost no text but has an image" and OCR'd. OCR'd pages skip table detection, since the table finder needs real text positions.

## Why hybrid search

Dense embeddings are good at paraphrase ("why do processes get stuck waiting for each other" finds the deadlock section) and bad at short exact tokens. Students type a lot of short exact tokens: TLB, SJF, SRTF, "Q4", years. BM25 is the opposite. Running both and fusing covers both cases.

## RRF instead of blending scores

Blending `a * bm25 + b * cosine` means normalising two scores that have nothing to do with each other, and the weights you tune are only right for the corpus you tuned them on. Reciprocal rank fusion only uses ranks: `1 / (60 + rank)` summed across lists. No tuning, and a passage that both retrievers like moves to the top. k = 60 is the value from the original paper.

## Reranking, and using it as the refusal signal

The cross-encoder (ms-marco MiniLM, 22M params) reads question and passage together and re-orders the fused top 40 or so. It's small enough to run on CPU for a few dozen pairs per question. Its logit is passed through a sigmoid so the score is 0..1 whatever model is plugged in.

That score doubles as the evidence check: if the best passage is below `MIN_EVIDENCE_SCORE`, we answer "not in your notes" without calling the LLM at all. That's cheaper and, more importantly, the LLM can't be tempted to answer from its own knowledge. The threshold is a precision/recall trade-off between answering unanswerable questions and refusing answerable ones; pick it by running `studyrag eval` at a few values and looking at `refusal_recall` vs `false_refusal_rate`.

There's a second line of defence: the prompt tells the model to output an exact marker when the sources don't cover the question, and the engine turns that into the same refusal. The marker is held back while streaming so the user never sees it flash up.

## Citations

Sources are numbered `[1]..[5]` in the prompt and the model is told to cite after every factual sentence. Afterwards:

- citations to numbers that weren't in the prompt are removed (small models do this),
- the share of longer sentences with no citation is measured; a lot of uncited sentences drops the confidence label.

This is a cheap proxy. The real faithfulness check (claims vs sources) is in the eval suite, because doing it on every request would double the latency.

## Storage: a numpy matrix, not a vector DB

A semester of notes is a few thousand chunks. Brute-force cosine similarity over a 5000 x 384 float32 matrix is under a millisecond, there's nothing to run or configure, and the whole index is three files you can delete. A vector DB starts paying off past a few hundred thousand chunks or when you need concurrent writers. The `Index` class is the only thing that knows how vectors are stored, so moving to Qdrant or pgvector means rewriting one class.

## Caching

Two levels, both in SQLite:

- exact: normalised question text (lowercase, punctuation stripped)
- semantic: cosine >= 0.95 against previous question embeddings, which catches "what is a deadlock" vs "what's deadlock?"

The cache key includes the index version and the model, so uploading a new document or switching models invalidates everything automatically. Questions with chat history aren't cached, since the same words can mean something different in context.

## Telemetry

Every request logs retrieval, rerank, time to first token, LLM time, total time, tokens and cost. The dashboard shows p50/p95 latency, cache hit rate, refusal rate and spend. Latency percentiles only include non-cached requests, otherwise a high cache hit rate makes the system look faster than it is.

## Evaluation design

Relevance labels are evidence phrases, not page numbers. A chunk counts as relevant if it contains one of the phrases. This survives re-chunking, which page or chunk-id labels do not.

Retrieval is evaluated separately from generation, and every retrieval mode is run side by side (BM25 only, vector only, hybrid, hybrid + rerank). When an answer is wrong, the first question is always "did the right passage reach the model?", and this answers it directly.

Generation metrics have a cheap lexical version that always runs (token F1 against a reference, and a word-overlap faithfulness check), plus an LLM-as-judge option. The lexical ones are crude and I wouldn't report them as the headline numbers, but they are deterministic and free, which is what a CI gate needs.

CI runs the full eval in offline mode (hashing embedder, lexical reranker, extractive answers) and fails if hit@5 drops below 0.85. It's a regression gate rather than a quality measurement.

## What I'd do next

- Query rewriting for follow-ups ("what about the second one?") using the chat history before retrieval.
- Grow the test set with real questions from a full semester, then tune chunk size and the refusal threshold on it.
- Multilingual model (bge-m3) for Nepali notes.
- Generate practice questions per unit from the past papers, with the answer key grounded in the notes.

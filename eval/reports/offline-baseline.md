# Eval run 20261213-161137

- **embedder**: hash-1024
- **reranker**: lexical
- **llm**: extractive/offline
- **chunks**: 33
- **cases**: 30

## Retrieval

| mode | hit@5 | recall@5 | mrr | ms_avg |
|---|---|---|---|---|
| bm25 | 1 | 1.0 | 0.904 | 0.1 |
| vector | 0.962 | 0.962 | 0.785 | 0.1 |
| hybrid | 1 | 1.0 | 0.859 | 0.2 |
| hybrid+rerank | 1 | 1.0 | 0.904 | 0.5 |

## Generation

| metric | value |
|---|---|
| cases | 30 |
| answer_rate | 0.962 |
| correctness_f1 | 0.336 |
| faithfulness_lexical | 1.0 |
| citation_accuracy | 0.96 |
| refusal_recall | 0.75 |
| false_refusal_rate | 0.038 |
| latency_ms_p50 | 0.8 |
| cost_usd_total | 0 |

## Cases worth looking at

- `sched-05` Which scheduling algorithms can cause starvation? (cited a passage without the evidence)
- `exam-01` How many marks was the deadlock question in the 2079 exam? (refused an answerable question)
- `none-03` Explain RAID 5 parity (answered an unanswerable question)

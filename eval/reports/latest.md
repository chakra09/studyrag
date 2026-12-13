# Eval run 20261213-225955

- **embedder**: hash-1024
- **reranker**: lexical
- **llm**: extractive/offline
- **chunks**: 32
- **cases**: 30

## Retrieval

| mode | hit@5 | recall@5 | mrr | ms_avg |
|---|---|---|---|---|
| bm25 | 0.923 | 0.923 | 0.846 | 0.1 |
| vector | 0.885 | 0.885 | 0.71 | 0.1 |
| hybrid | 0.923 | 0.923 | 0.801 | 0.1 |
| hybrid+rerank | 0.923 | 0.923 | 0.846 | 0.5 |

## Generation

| metric | value |
|---|---|
| cases | 30 |
| answer_rate | 0.923 |
| correctness_f1 | 0.326 |
| faithfulness_lexical | 1.0 |
| citation_accuracy | 0.917 |
| refusal_recall | 0.75 |
| false_refusal_rate | 0.077 |
| latency_ms_p50 | 0.7 |
| cost_usd_total | 0 |

## Cases worth looking at

- `sched-05` Which scheduling algorithms can cause starvation? (cited a passage without the evidence)
- `disk-01` Why is SCAN called the elevator algorithm? (cited a passage without the evidence)
- `disk-02` What is the problem with SSTF disk scheduling? (refused an answerable question)
- `exam-01` How many marks was the deadlock question in the 2079 exam? (refused an answerable question)
- `none-03` Explain RAID 5 parity (answered an unanswerable question)

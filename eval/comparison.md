# Retrieval Comparison

Golden Set: 30 questions.
Unanswerable questions are excluded from retrieval metrics.
Answerable questions: 25.
Evaluation cutoff: Top-5.

## Source-Level Retrieval Metrics

| Method | Recall@5 | Source-level MRR | Hits |
|---|---:|---:|---:|
| Vector Search | 96.00% | 0.9333 | 24/25 |
| Keyword Search | 80.00% | 0.7000 | 20/25 |
| Hybrid Search | 100.00% | 0.8800 | 25/25 |

## Interpretation

- Recall@5 measures whether the expected document appears in the first five results.
- Source-level MRR measures the reciprocal rank of the first result from the expected document.
- A document match does not guarantee that the retrieved chunk contains the correct answer.
- Multiple chunks from the same document can make source-level ranking look better than actual answer retrieval.

These metrics evaluate document-level retrieval, not exact answer-chunk retrieval or answer correctness.

## Evaluation Limitation

Exact answer-chunk Recall@k and MRR require chunk-level relevance labels.
They are not calculated by this evaluation script.
See `errors.md` for the manually investigated Hybrid retrieval cases.

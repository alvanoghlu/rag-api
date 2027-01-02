# Multilingual Reranker Experiment

## 1. Objective

Evaluate whether a multilingual cross-encoder reranker improves the ranking of relevant evidence chunks in the existing RAG retrieval pipeline.

The experiment compares hybrid retrieval results against reranked candidates.

This is an offline evaluation. The reranker has not been integrated into the production RAG pipeline.

## 2. Model and Configuration

| Parameter | Value |
|---|---|
| Model | `BAAI/bge-reranker-v2-m3` |
| Architecture | Cross-encoder |
| Candidate limit | 20 |
| Top-k | 5 |
| Batch size | 2 |
| Device | NVIDIA CUDA GPU |
| Precision | FP16 |

The reranker receives a query and candidate document chunks, calculates relevance scores, and reorders the candidates.

The scores are ranking scores, not calibrated probabilities.

## 3. Evaluation Dataset

The multilingual golden set contains:

- 30 questions in total.
- 25 answerable questions.
- 5 unanswerable questions.
- Azerbaijani, Turkish, and English queries.

Evidence-level evaluation checks whether all expected evidence phrases appear in the same retrieved chunk.

This is stricter than source/page-level evaluation.

## 4. Results

Evaluation report: `eval/results/reranker_20270102_145916.md`

| Metric | Hybrid Search | Reranker |
|---|---:|---:|
| Source/Page Recall@5 | 100% | 100% |
| Source/Page MRR | 0.8800 | 1.0000 |
| Evidence Recall@5 | 96% | 100% |
| Evidence MRR | 0.8380 | 0.9800 |

### Latency

| Operation | Average latency |
|---|---:|
| Hybrid retrieval | 68.4 ms |
| Reranking | 213.5 ms |

The reranker improved evidence retrieval metrics, but introduced additional inference latency.

## 5. Findings

- Source/page Recall@5 remained unchanged at 100%.
- Evidence Recall@5 improved from 96% to 100%.
- Evidence MRR improved from 0.8380 to 0.9800.
- The reranker improved the ranking of relevant evidence chunks.
- Additional inference latency is an important trade-off.

The results indicate that reranking can improve evidence ordering even when source/page-level recall is already high.

## 6. Limitations

- The experiment uses a fixed golden set of 30 questions.
- Reranking cannot recover relevant evidence absent from the initial candidate pool.
- Evidence matching depends on expected evidence phrases defined in the golden set.
- Reranker scores are not confidence probabilities and should not be used directly as answerability thresholds.
- The detailed behavior on all unanswerable questions has not yet received a separate manual audit.
- Latency measurements were obtained in the local evaluation environment and may differ in production.

## 7. Production Decision

The reranker is not enabled in the production RAG pipeline.

Although evidence retrieval metrics improved, the additional inference latency must be evaluated against generation quality, user experience, and production resource requirements.

A separate production integration experiment should be conducted before adoption.

## 8. Reproducibility

Experiment scripts:

- `eval/reranker_experiment.py`
- `eval/reranker_full_evaluation.py`

Evaluation outputs:

- `eval/results/reranker_20270102_143452.json`
- `eval/results/reranker_20270102_143452.md`
- `eval/results/reranker_20270102_145916.json`
- `eval/results/reranker_20270102_145916.md`

The JSON reports preserve detailed per-question results. The Markdown reports provide readable summaries.

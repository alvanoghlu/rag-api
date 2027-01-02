
# RAG Retrieval Experiments

## Objective

Evaluate retrieval configuration changes using the multilingual golden set.

The experiments measure Recall@5, Mean Reciprocal Rank (MRR), and average retrieval latency. Each experiment changes one configuration parameter while keeping the other parameters unchanged.

## Baseline

| Parameter | Value |
|---|---:|
| Run ID | `20270102_110818` |
| Top-k | 5 |
| Candidate limit | 20 |
| Recall@5 | 100% |
| MRR | 0.8800 |
| Average retrieval latency | 103.80 ms |

## Experiment 1 — Candidate limit: 20 → 10

| Metric | Baseline (20) | Experiment (10) |
|---|---:|---:|
| Recall@5 | 100% | 100% |
| MRR | 0.8800 | 0.8833 |
| Average retrieval latency | 103.80 ms | 71.12 ms |

**Run ID:** `20270102_111032`

### Findings

- Recall@5 remained unchanged.
- MRR improved slightly.
- Average retrieval latency decreased by approximately 31.5%.
- Result: Positive in retrieval-only evaluation.

## Experiment 2 — Candidate limit: 10 → 5

| Metric | Candidate limit 10 | Candidate limit 5 |
|---|---:|---:|
| Recall@5 | 100% | 100% |
| MRR | 0.8833 | 0.9033 |
| Average retrieval latency | 71.12 ms | 58.21 ms |

**Run ID:** `20270102_111158`

### Findings

- Recall@5 remained unchanged.
- MRR improved from 0.8833 to 0.9033.
- Average retrieval latency decreased by approximately 18.2%.
- Result: Positive in retrieval-only evaluation.

## Retrieval Configuration Comparison

| Candidate limit | Recall@5 | MRR | Average retrieval latency |
|---:|---:|---:|---:|
| 20 | 100% | 0.8800 | 103.80 ms |
| 10 | 100% | 0.8833 | 71.12 ms |
| 5 | 100% | 0.9033 | 58.21 ms |

Candidate limit 5 achieved the best retrieval-only metrics in these experiments.

This result does not automatically establish that candidate limit 5 is optimal for every production workload. The evaluation uses a fixed golden set.

## Full Evaluation Baseline

**Run ID:** `20270102_111546`

| Metric | Result |
|---|---:|
| Questions | 30 |
| Retrieval success | 30/30 |
| Recall@5 | 100% |
| MRR | 0.9033 |
| Faithfulness | 95.45% |
| False abstentions | 2 |
| False answers | 0 |
| Answerability accuracy | 93.10% |
| Average end-to-end latency | 5114.10 ms |

The full evaluation includes retrieval, answer generation, and LLM-as-a-Judge evaluation. Its latency is therefore not directly comparable to retrieval-only latency.

## Additional Experiment — Distance Filtering

The distance filtering experiment is implemented separately in `compare_distance_filter.py`.

It compares evaluation behavior with and without the distance filter. The production threshold was not changed as a result of this experiment.

The experiment indicated that disabling distance filtering can introduce irrelevant context. The existing production threshold was therefore retained.

## Conclusions

- Candidate limit 5 performed best in the retrieval-only comparison.
- Retrieval recall remained at 100% across all three candidate-limit configurations.
- Retrieval latency decreased as the candidate limit was reduced.
- Full evaluation remains necessary because retrieval metrics alone do not measure answer faithfulness or answerability.
- Configuration changes must be evaluated independently before being adopted in production.

## Reproducibility

Evaluation outputs are stored in `eval/results/` as timestamped JSON and Markdown reports.

The JSON files preserve detailed results and configuration metadata. Markdown files provide readable summaries.

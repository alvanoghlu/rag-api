
# Evaluation

## Overview

The project contains evaluation scripts for:

- RAG answer behavior
- Retrieval quality
- Hybrid versus vector retrieval
- Multilingual retrieval
- Multilingual answer-language behavior
- Prompt-injection scenarios

Evaluation results are development measurements. They do not establish production-level reliability.

## 1. RAG Answer Evaluation

Run the Day 53 evaluation against a running API:

```bash
python eval/day53_rag_test.py
```

The evaluation includes:

- Answerable questions
- Questions with unavailable answers
- Questions involving conflicting document information
- Generated answers and source references
- API request and response behavior

## 2. Hybrid Retrieval Evaluation

Run:

```bash
python eval/hybrid_retrieval_quality.py
```

The evaluation compares vector retrieval with hybrid retrieval using:

- Hit Rate
- Recall
- Precision
- Mean Reciprocal Rank (MRR)

### Latest observed results

The current evaluation uses 15 questions.

| K | Metric | Vector | Hybrid |
|---:|---|---:|---:|
| 3 | Hit Rate | 93.33% | 100% |
| 3 | Recall | 90.00% | 96.67% |
| 3 | Precision | 31.11% | 33.33% |
| 3 | MRR | 0.9000 | 0.9556 |
| 5 | Hit Rate | 100% | 100% |
| 5 | Recall | 96.67% | 96.67% |
| 5 | Precision | 20.00% | 20.00% |
| 5 | MRR | 0.9167 | 0.9556 |
| 8 | Hit Rate | 100% | 100% |
| 8 | Recall | 96.67% | 96.67% |
| 8 | Precision | 12.50% | 12.50% |
| 8 | MRR | 0.9167 | 0.9556 |

### Interpretation

Hybrid retrieval improves ranking quality, as reflected by MRR, at all tested K values.

At K=3, hybrid retrieval also improves Hit Rate, Recall, and Precision.

At K=5 and K=8, Hit Rate and Recall are unchanged, while MRR remains higher for hybrid retrieval.

## 3. Multilingual Retrieval Evaluation

Run:

```bash
python eval/multilingual_retrieval.py
```

The current evaluation includes 15 questions across Azerbaijani, Turkish, and English.

| Metric | Result |
|---|---:|
| Questions | 15 |
| Relevant results in Top-5 | 15 |
| Top-5 success rate | 100% |

The evaluation includes cross-language question-document pairs.

These results are based on a small test set and are not a guarantee of general multilingual retrieval performance.

## 4. Multilingual Answer-Language Evaluation

A separate 15-question evaluation checked whether generated answers matched the language of the corresponding questions.

| Metric | Result |
|---|---:|
| Successful API responses | 15/15 |
| Correct answer language | 15/15 |
| Wrong-language responses | 0 |
| Failed requests | 0 |

Language correctness and factual correctness are separate evaluation dimensions. A response can use the correct language while still containing an inaccurate answer.

## 5. Standard Test Suite

Run:

```bash
python -m pytest -q
```

Latest observed result:

```text
68 passed, 1 deselected
```

The deselected test is marked as an LLM integration test and excluded by the default pytest configuration.

## 6. LLM Integration Test

Run the prompt-injection integration test separately:

```bash
python -m pytest -m llm -o addopts="" -v -s tests/test_prompt_injection.py
```

The tested scenario checks whether the model:

- Uses relevant factual information from retrieved documents.
- Ignores embedded malicious instructions.
- Does not reveal the system prompt.
- Does not output a hidden test marker.

The tested scenario passed five runs.

This is a limited integration test, not proof that all prompt-injection attacks are prevented.

## 7. Code Quality

Run:

```bash
ruff check .
ruff format --check .
```

Both checks should pass before committing changes.

## 8. Evaluation Limitations

- The current evaluation datasets are small.
- Results depend on the selected questions and relevance labels.
- Retrieval metrics do not directly measure answer factuality.
- Correct answer language does not imply factual correctness.
- Passing an integration test does not establish complete security.
- Evaluation results should be updated whenever retrieval logic, prompts, or embedding models change.

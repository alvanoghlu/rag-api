
# Retrieval

## Overview

The RAG API combines vector similarity search and PostgreSQL keyword search.

The objective is to retrieve relevant document chunks using both semantic similarity and lexical matching.

## 1. Vector Search

Vector search uses Sentence Transformers and pgvector.

Processing:

1. Convert the question into a 384-dimensional embedding.
2. Compare the query embedding with stored chunk embeddings.
3. Use cosine-distance-based ranking.
4. Apply document-level access restrictions in the database query.
5. Return the highest-ranked authorized chunks.

An HNSW index supports efficient approximate nearest-neighbor retrieval.

## 2. Keyword Search

Keyword search uses PostgreSQL full-text search.

The query configuration is selected according to the detected question language:

- English questions use the English configuration.
- Azerbaijani and Turkish questions use the `simple` configuration.

The keyword query applies the same document-level access restrictions as vector search.

The `simple` configuration tokenizes text but does not provide language-specific stemming or lemmatization.

## 3. Hybrid Search

Hybrid search combines the results from vector retrieval and keyword retrieval.

This helps cover two different retrieval signals:

- Vector search captures semantic similarity.
- Keyword search captures lexical matches.

Both retrieval paths apply document permissions before their results are combined.

## 4. Reciprocal Rank Fusion

The application uses Reciprocal Rank Fusion (RRF) to combine rankings.

The RRF score for a result is calculated as:

```text
RRF score = sum(1 / (k + rank))
```

Where:

- `k` is a ranking constant.
- `rank` is the result position in an individual retrieval list.

A chunk appearing near the top of both result lists receives a higher combined score.

Duplicate chunks are identified using their content, source, and page metadata.

## 5. Cosine-Distance Threshold

The RAG pipeline uses:

```python
MAX_DISTANCE = 0.48
```

The threshold is used to reject retrieved context when its cosine distance is above the configured maximum.

A lower cosine distance indicates greater similarity.

The threshold is a retrieval-quality control, not a guarantee that the retrieved text is factually sufficient to answer the question.

## 6. Retrieval Evaluation

The current 15-question comparison produced these results:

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

Hybrid search improved MRR at all tested K values.

These results are based on a small evaluation dataset and should be treated as development measurements, not production guarantees.

## 7. Multilingual Retrieval

The multilingual embedding model allows questions and relevant document chunks in different languages to be compared semantically.

The current multilingual retrieval evaluation contains 15 questions across Azerbaijani, Turkish, and English.

All 15 questions returned a relevant result in the Top-5.

The sample is too small to establish general multilingual retrieval performance.

## 8. Known Retrieval Limitations

- Azerbaijani and Turkish keyword search does not use language-specific stemming or lemmatization.
- Language detection is heuristic.
- Retrieval quality depends on chunk boundaries and document quality.
- A cosine-distance threshold requires evaluation and calibration against representative data.
- A retrieved chunk may be similar to a question without containing enough evidence to answer it.
- Current evaluation datasets are small.

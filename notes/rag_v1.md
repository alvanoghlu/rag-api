
# Naive RAG v1 Evaluation

## Test Configuration

- Retrieval: PostgreSQL + pgvector
- Embedding model: paraphrase-multilingual-MiniLM-L12-v2
- Top-k: 3
- Generation: Offline mock
- Total questions: 10

## Evaluation Results

| # | Retrieval correct? | Answer correct? | Source correct? | Abstention correct? | Notes |
|---|---|---|---|---|---|
| 1 | Yes | N/A | Yes | N/A | Correct chunk ranked first. |
| 2 | Yes | N/A | Yes | N/A | Correct chunk ranked first. |
| 3 | Yes | N/A | Yes | N/A | Correct chunk ranked first. |
| 4 | Yes | N/A | Yes | N/A | Correct FAQ chunk ranked second. |
| 5 | Yes | N/A | Yes | N/A | Correct FAQ chunk ranked first. |
| 6 | Yes | N/A | Yes | N/A | Relevant user guide chunk ranked third. |
| 7 | Yes | N/A | Yes | N/A | Correct chunk ranked first. |
| 8 | No | N/A | N/A | N/A | No answer in documents. |
| 9 | No | N/A | N/A | N/A | No answer in documents. |
| 10 | No | N/A | N/A | N/A | Irrelevant company policy chunk ranked first. |

## Retrieval Summary

- Answerable questions: 7
- Relevant chunk found in top-3: 7/7
- Unanswerable questions: 3
- Unanswerable questions with irrelevant chunks retrieved: 3/3

## Error Log

| Question | Error type | Description | Possible cause |
|---|---|---|---|
| 4 | Ranking issue | FAQ chunk ranked second instead of first. | Semantic similarity ranking |
| 6 | Chunking / ranking issue | Relevant support request content ranked third. | Content split across chunks |
| 8 | False positive retrieval | Irrelevant chunks returned for annual revenue. | No similarity threshold |
| 9 | False positive retrieval | Irrelevant chunks returned for CEO. | No similarity threshold |
| 10 | False positive retrieval | Working hours chunk ranked first for employee count. | Semantic similarity without relevance validation |

## Limitations

- Generation was not evaluated because the LLM API was not configured.
- The offline mock only verifies retrieval and context preparation.
- The system always retrieves top-k chunks, even when no relevant answer exists.
- Similarity distance alone does not guarantee factual relevance.

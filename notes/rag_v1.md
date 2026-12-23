cat > notes/rag_v1.md <<'EOF'
# Naive RAG v1 Evaluation

## Test Configuration

- Retrieval: PostgreSQL + pgvector
- Embedding model: paraphrase-multilingual-MiniLM-L12-v2
- Embedding dimensions: 384
- Retrieval strategy: Cosine similarity
- Top-k: 3
- Chunking: Section-aware chunking
- Generation: Gemini API
- Model: gemini-3.5-flash-lite
- Total questions: 10
- Answerable questions: 7
- Unanswerable questions: 3

## Retrieval Evaluation

| # | Retrieval result | Notes |
|---|---|---|
| 1 | Correct | Relevant chunk retrieved. |
| 2 | Correct | Relevant chunk retrieved. |
| 3 | Correct | Relevant chunk retrieved. |
| 4 | Correct | Relevant FAQ chunk retrieved. |
| 5 | Correct | Relevant FAQ chunk retrieved. |
| 6 | Correct | Full support request section retrieved after section-aware chunking. |
| 7 | Correct | Relevant chunk retrieved. |
| 8 | False positive | No answer exists in the documents. |
| 9 | False positive | No answer exists in the documents. |
| 10 | False positive | No answer exists in the documents. |

### Retrieval Summary

- Answerable questions with relevant chunks retrieved: 7/7
- Unanswerable questions: 3
- Unanswerable questions returning irrelevant chunks: 3/3
- Retrieval limitation: The system always returns top-k chunks, even when they are irrelevant.

## Generation Evaluation

| # | Question category | Expected behavior | Actual result |
|---|---|---|---|
| 1 | Working hours | Provide an answer | Correct |
| 2 | Annual leave | Provide an answer | Correct |
| 3 | Remote work policy | Provide an answer | Correct |
| 4 | Salary payment | Provide an answer | Correct |
| 5 | Password reset | Provide an answer | Correct |
| 6 | Support request | Provide an answer | Correct |
| 7 | Profile changes | Provide an answer | Correct |
| 8 | Company revenue | Abstain | Correct abstention |
| 9 | CEO identity | Abstain | Correct abstention |
| 10 | Employee count | Abstain | Correct abstention |

### Generation Summary

- Total questions: 10
- Successful evaluations: 10/10
- Answerable questions answered: 7/7
- Unanswerable questions correctly rejected: 3/3
- Answerability decision accuracy: 100%
- Average latency: 1.01 seconds

Note: Answerability decision accuracy measures whether the system answered or abstained appropriately. It does not independently verify the factual correctness of every generated answer.

## Error Log

| Question | Error type | Description | Resolution / Possible cause |
|---|---|---|---|
| 4 | Ranking issue | Relevant FAQ chunk was initially ranked second. | Retrieval ranking can be improved. |
| 6 | Chunking issue | Support request instructions were initially split across chunks. | Fixed with section-aware chunking. |
| 8 | False positive retrieval | Irrelevant chunks were returned for annual revenue. | No similarity threshold. |
| 9 | False positive retrieval | Irrelevant chunks were returned for CEO identity. | No similarity threshold. |
| 10 | False positive retrieval | Irrelevant working-hours content was returned for employee count. | No similarity threshold or relevance validation. |

## Improvements Implemented

- Integrated Gemini API for real answer generation.
- Added a prompt that restricts answers to retrieved context.
- Added explicit abstention behavior when information is unavailable.
- Added source filename and page metadata to the context.
- Improved chunking to preserve numbered document sections.
- Added tests for section-aware chunking.
- Re-evaluated all 10 questions after the chunking improvement.

## Limitations

- Retrieval always returns top-k chunks, even when no relevant information exists.
- Similarity distance alone does not guarantee factual relevance.
- The current evaluation measures answerability decisions, not independently verified factual correctness.
- The system does not yet use reranking, hybrid search, or metadata filtering.

## Future Improvements

- Add a similarity threshold.
- Implement hybrid search.
- Add a reranking stage.
- Improve retrieval evaluation with precision@k and recall@k.
- Add metadata filtering.
- Build a FastAPI endpoint for the RAG pipeline.
EOF
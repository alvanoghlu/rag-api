# RAG API

A Retrieval-Augmented Generation (RAG) API built with Python, FastAPI, PostgreSQL, pgvector, Sentence Transformers, and Google Gemini.

The application ingests PDF documents, extracts and chunks their text, generates multilingual embeddings, stores them in PostgreSQL, retrieves relevant information through vector similarity search, and generates context-grounded answers using Google Gemini.

## Architecture

The application consists of two main pipelines.

### 1. Document Ingestion Pipeline

1. A client uploads a PDF through the `/ingest` endpoint.
2. The API validates the file type, size, PDF signature, and document structure.
3. Text is extracted from individual PDF pages.
4. Extracted text is split into overlapping, section-aware chunks.
5. Sentence Transformers generates multilingual embeddings.
6. Document metadata, text chunks, page numbers, and embeddings are stored in PostgreSQL with pgvector.

### 2. Question Answering Pipeline

1. A client submits a question through the `/ask` endpoint.
2. The question is converted into an embedding using the same embedding model.
3. PostgreSQL retrieves relevant chunks using vector similarity search.
4. The retrieved chunks are assembled into a structured context.
5. The question and context are sent to Google Gemini.
6. Gemini generates a JSON response containing an answer and source references.
7. Pydantic validates the generated response.
8. Source references are checked against the retrieved chunks, and duplicate references are removed.
9. The API returns the answer and validated source metadata.

## Tech Stack

- Python 3.13
- FastAPI
- PostgreSQL
- pgvector
- Sentence Transformers
- Google Gemini API
- PyTorch
- NumPy
- Psycopg
- PyPDF
- Pydantic
- Pytest
- Ruff
- Docker
- Docker Compose

## Embedding Model

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

- Multilingual sentence embedding model
- Vector dimension: 384
- Used for both document chunks and user questions
- Cosine similarity-based semantic retrieval

The same embedding model must be used for documents and queries to keep their vectors in the same embedding space.

## Project Structure

```text
rag-api/
├── eval/
│   ├── day53_rag_test.py
│   ├── diagnose_retrieval.py
│   └── results_generation.json
├── prompts/
│   ├── rag_v1.txt
│   ├── rag_v2.txt
│   └── rag_v3.txt
├── sql/
│   └── init.sql
├── tests/
│   ├── test_api.py
│   ├── test_chunking.py
│   ├── test_rag.py
│   └── test_similarity.py
├── chunking.py
├── database.py
├── embed.py
├── llm.py
├── main.py
├── pdf_reader.py
├── rag.py
├── schemas.py
├── search.py
├── similarity.py
├── store.py
├── eval_rag.py
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

Local environment files, PDF uploads, database backups, and generated evaluation output are excluded from version control where appropriate.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/alvanoghlu/rag-api.git
cd rag-api
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ragdb
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace `your_gemini_api_key` with your own Google Gemini API key.

Never commit `.env` or expose API credentials.

### 5. Start PostgreSQL with pgvector

Start the database service:

```bash
docker compose up -d db
```

Initialize the database schema when setting up a new database:

```bash
docker compose exec -T db psql -U postgres -d ragdb < sql/init.sql
```

Do not rerun database initialization blindly on an existing database. Check the SQL script and current schema first.

## Running the API

### Option A: Run the API locally

With PostgreSQL running, start FastAPI:

```bash
uvicorn main:app --reload
```

### Option B: Run the application with Docker Compose

Build the API image:

```bash
docker compose build api
```

Start the application:

```bash
docker compose up -d
```

Check the service status:

```bash
docker compose ps
```

View API logs:

```bash
docker compose logs -f api
```

Stop the services without deleting persistent database data:

```bash
docker compose down
```

The PostgreSQL volume contains persistent application data. Do not use `docker compose down -v` unless intentionally deleting that data.

## API Documentation

When the API is running:

- API base URL: `http://127.0.0.1:8000`
- Interactive Swagger documentation: `http://127.0.0.1:8000/docs`

## API Endpoints

### 1. Health Check

**GET /**

Checks whether the API is running.

Example response:

```json
{
  "status": "ok",
  "message": "RAG API is running."
}
```

### 2. Document Ingestion

**POST /ingest**

Uploads a PDF, extracts its text, generates chunks and embeddings, and stores the document and its chunks in PostgreSQL.

Validation includes:

- PDF files only.
- Maximum file size: 10 MB.
- Empty files are rejected.
- Invalid PDF signatures are rejected.
- Encrypted PDFs are rejected.
- PDFs without extractable text are rejected.

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/ingest" \
  -F "file=@company_policy.pdf"
```

Example response:

```json
{
  "document_id": 1,
  "filename": "company_policy.pdf",
  "chunks_created": 5
}
```

The returned values depend on the uploaded document.

### 3. Ask a Question

**POST /ask**

Accepts a question, retrieves relevant document chunks, and generates an answer using Google Gemini.

Example request:

```json
{
  "question": "What are the rules for remote work?"
}
```

Example response:

```json
{
  "answer": "Employees may request remote-working days subject to manager approval.",
  "sources": [
    {
      "source": "company_policy.pdf",
      "page": 1
    }
  ]
}
```

The actual answer and sources depend on the uploaded documents and retrieved context.

## LLM Output Validation

The RAG pipeline uses a structured JSON output contract.

Gemini is instructed to return:

- `answer`: the generated answer.
- `sources`: a list of source filenames and page numbers.

The response is validated using Pydantic models:

- `GeneratedRAGAnswer`
- `GeneratedSource`

The API rejects malformed or structurally invalid model responses instead of silently treating them as valid answers.

### Source Validation

The application checks whether each model-provided `(source, page)` pair exists among the retrieved chunks. Duplicate source references are removed.

This validation ensures that returned source metadata refers to retrieved material.

**Important limitation:** Matching a source filename and page number does not independently prove that the cited text semantically supports every claim in the generated answer. Semantic citation verification remains a potential improvement.

## Database Schema

### documents

Stores metadata about uploaded PDF documents.

| Column | Type | Description |
|---|---|---|
| id | BIGSERIAL | Primary key |
| filename | TEXT | Uploaded PDF filename |
| created_at | TIMESTAMPTZ | Upload timestamp |

### chunks

Stores extracted document chunks and their embeddings.

| Column | Type | Description |
|---|---|---|
| id | BIGSERIAL | Primary key |
| document_id | BIGINT | Reference to documents.id |
| content | TEXT | Extracted text chunk |
| source | TEXT | Original filename |
| page | INTEGER | Source page number |
| embedding | VECTOR(384) | Text embedding |

The `document_id` foreign key uses `ON DELETE CASCADE`, so deleting a document also deletes its associated chunks.

The database uses pgvector for vector storage and similarity search, with HNSW indexing configured in the database schema.

## Evaluation

The repository contains evaluation scripts for RAG answer generation and retrieval diagnostics.

Run the Day 53 evaluation against a running API:

```bash
python eval/day53_rag_test.py
```

The evaluation checks representative questions, including:

- Answerable questions.
- Questions whose answers are unavailable in the documents.
- Questions involving conflicting document information.
- Generated answers and source references.
- API request success and response behavior.

The Day 53 evaluation output is generated locally and is excluded from Git.

### Latest Observed Evaluation

In the latest 15-question evaluation run:

| Metric | Result |
|---|---:|
| Total questions | 15 |
| Successful API responses | 14/15 |
| Failed API responses | 1/15 |

The failed request was associated with a temporary Google Gemini upstream `503 UNAVAILABLE` response caused by model capacity. The same question succeeded when retried manually.

This result should be interpreted as an observed API availability issue, not as evidence of a retrieval or answer-quality failure.

Earlier evaluation results are retained separately in `eval/results_generation.json` and should not be interpreted as the latest Day 53 evaluation.

## Testing

Run the complete test suite:

```bash
python -m pytest -v
```

Check code quality:

```bash
ruff check .
ruff format --check .
```

The current test suite contains 31 passing tests.

Test coverage includes:

- Text chunking
- Section-aware chunking
- RAG context construction
- Prompt loading
- RAG answer generation
- Structured LLM response validation
- Source metadata validation
- Vector similarity calculations
- FastAPI endpoint behavior
- API error handling

## Logging and Error Handling

The API uses Python's standard logging module.

Unexpected errors during PDF extraction, document ingestion, and RAG answer generation are logged with exception details.

The API returns controlled error responses to clients while preserving stack traces in application logs for debugging.

For Docker deployments, logs can be inspected with:

```bash
docker compose logs -f api
```

## Current Features

- PDF text extraction
- PDF upload validation
- Section-aware text chunking with overlap
- Multilingual embedding generation
- PostgreSQL vector storage
- pgvector cosine similarity search
- HNSW indexing
- Semantic retrieval
- Google Gemini integration
- Context-grounded answer generation
- Structured JSON output from the LLM
- Pydantic response validation
- Retrieved-source metadata validation
- Unanswerable question handling
- RAG evaluation scripts
- FastAPI REST API
- PDF document ingestion endpoint
- Question-answering endpoint
- Document and chunk relationship management
- Application logging and error handling
- Dockerized API deployment
- Docker Compose service orchestration
- Unit and API testing with Pytest
- Code quality checks with Ruff

## Future Improvements

- Semantic citation verification
- Metadata filtering
- More comprehensive retrieval evaluation
- Hybrid search (keyword + vector search)
- Reranking
- Conversation history and multi-turn RAG
- Improved retry and backoff strategies for upstream LLM failures
- Production deployment and monitoring
EOF

## Security

Retrieved text must be treated as untrusted data.

The application enforces document-level access control before retrieval.
Vector and keyword searches join chunks with documents and filter results
by document ownership or public access permissions.
The LLM receives only the authorized retrieved context, while prompt
instructions explicitly prohibit following commands embedded in documents.

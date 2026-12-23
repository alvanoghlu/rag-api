
# RAG API

A Retrieval-Augmented Generation (RAG) API built with Python, FastAPI, PostgreSQL, pgvector, Sentence Transformers, and Google Gemini.

The system ingests PDF documents, converts their content into vector embeddings, stores them in PostgreSQL, retrieves relevant information through semantic search, and generates context-grounded answers using an LLM.

## Architecture

The application consists of two main pipelines:

### 1. Document Ingestion Pipeline

1. Upload a PDF document through the API.
2. Validate the file type, size, and PDF structure.
3. Extract text from each page.
4. Split extracted text into overlapping chunks.
5. Generate multilingual embeddings.
6. Store document metadata and chunks in PostgreSQL with pgvector.

### 2. Question Answering Pipeline

1. Receive a user question.
2. Generate an embedding for the question.
3. Retrieve the most relevant chunks using vector similarity search.
4. Construct a context from retrieved documents.
5. Send the question and context to Google Gemini.
6. Return the generated answer with source metadata.

## Tech Stack

- Python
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

## Embedding Model

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

- Multilingual embedding model
- Vector dimension: 384
- Cosine similarity for semantic retrieval

## Project Structure

```text
rag-api/
├── sql/
│   └── init.sql
├── tests/
│   └── test_api.py
├── eval/
│   └── results_generation.json
├── chunking.py
├── database.py
├── embed.py
├── llm.py
├── main.py
├── rag.py
├── schemas.py
├── search.py
├── store.py
├── eval_rag.py
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/alvanoghlu/rag-api.git
cd rag-api
```

### 2. Create a virtual environment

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

Never commit your `.env` file or expose your API key.

### 5. Start PostgreSQL with pgvector

Start the database using Docker Compose:

```bash
docker compose up -d db
```

Initialize the database schema:

```bash
docker compose exec -T db psql -U postgres -d ragdb < sql/init.sql
```

## Running the API

Start the FastAPI application:

```bash
uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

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

Uploads a PDF document, extracts its text, generates chunks and embeddings, and stores the document and its chunks in PostgreSQL.

Validation rules:

- PDF files only.
- Maximum file size: 10 MB.
- Empty files are rejected.
- Invalid and encrypted PDFs are rejected.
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

## Evaluation

Run the RAG generation evaluation:

```bash
python eval_rag.py
```

The evaluation checks:

- Whether answerable questions receive answers.
- Whether unanswerable questions are correctly rejected.
- Whether the model returns `I don't know.` when information is unavailable.
- Response latency.

Evaluation results are saved in:

```text
eval/results_generation.json
```

### Latest Evaluation Results

| Metric | Result |
|---|---:|
| Total questions | 10 |
| Answerable questions answered | 7/7 |
| Correct abstentions | 3/3 |
| Answerability decision accuracy | 100% |
| Average latency | 1.01 seconds |

**Note:** Answerability decision accuracy measures whether the system correctly answers or abstains. It does not independently measure the factual correctness of every generated answer.

## Testing

Run the test suite:

```bash
python -m pytest -v
```

Check code quality:

```bash
ruff check .
ruff format --check .
```

Current test coverage includes:

- Text chunking
- Section-aware chunking
- RAG context construction
- Prompt loading
- RAG answer generation
- Input validation
- Vector similarity calculations
- FastAPI endpoint behavior
- API error handling

Latest test result: **25 tests passed.**

## Current Features

- PDF text extraction
- Section-aware text chunking with overlap
- Multilingual embedding generation
- PostgreSQL vector storage
- pgvector cosine similarity search
- HNSW indexing
- Semantic retrieval
- Google Gemini integration
- Context-grounded RAG answer generation
- Source metadata in generated answers
- Unanswerable question handling
- RAG generation evaluation
- FastAPI REST API
- PDF document ingestion endpoint
- Question-answering endpoint
- Document and chunk relationship management
- Unit and API testing with Pytest
- Code quality checks with Ruff

## Future Improvements

- Metadata filtering
- Improved retrieval evaluation
- Hybrid search (keyword + vector search)
- Reranking
- Conversation history and multi-turn RAG
- Dockerized application deployment

# RAG API

A Retrieval-Augmented Generation (RAG) API built with Python, FastAPI, PostgreSQL, pgvector, Sentence Transformers, and Google Gemini.

The application ingests PDF documents, extracts and chunks their text, generates multilingual embeddings, stores them in PostgreSQL, retrieves relevant information through hybrid search, and generates context-grounded answers using Google Gemini.

The project also implements document-level access control, structured LLM output validation, multilingual answer generation, and protection against indirect prompt injection.

## Architecture

The application consists of two main pipelines.

### 1. Document Ingestion Pipeline

1. A client uploads a PDF through the `/ingest` endpoint.
2. The API validates the file type, size, PDF signature, and document structure.
3. Text is extracted from individual PDF pages.
4. Extracted text is split into overlapping, section-aware chunks.
5. Sentence Transformers generates multilingual embeddings.
6. Document metadata, access permissions, text chunks, page numbers, and embeddings are stored in PostgreSQL with pgvector.

### 2. Question Answering Pipeline

1. A client submits a question through the `/ask` endpoint.
2. The API detects the question language.
3. The question is converted into an embedding using the same embedding model used during ingestion.
4. PostgreSQL retrieves authorized chunks using vector similarity and keyword search.
5. The retrieved chunks are assembled into a structured context.
6. The question and context are sent to Google Gemini with language-specific instructions.
7. Gemini generates a structured JSON response containing an answer and source references.
8. Pydantic validates the generated response.
9. Source references are checked against the retrieved chunks, and duplicate references are removed.
10. The API returns the answer and validated source metadata.

Document access permissions are enforced during retrieval, before document content is passed to the LLM.

## Tech Stack

- Python 3.12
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
- Supports semantic retrieval across multiple languages
- Cosine similarity-based vector search

The same embedding model must be used for documents and queries to keep their vectors in the same embedding space.

## Project Structure

```text
rag-api/
├── eval/
│   ├── day53_rag_test.py
│   ├── diagnose_retrieval.py
│   └── ...
├── prompts/
│   ├── rag_v1.txt
│   ├── rag_v2.txt
│   └── rag_v3.txt
├── sql/
│   ├── init.sql
│   └── migrations/
├── tests/
│   ├── test_api.py
│   ├── test_chunking.py
│   ├── test_rag.py
│   ├── test_similarity.py
│   └── test_prompt_injection.py
├── chunking.py
├── database.py
├── embed.py
├── language.py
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

For an existing database, apply the required migrations instead of blindly rerunning the initialization script.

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

The endpoint supports document ownership and access-level settings.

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
  -F "file=@company_policy.pdf" \
  -F "user_id=1" \
  -F "access_level=private"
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

Accepts a question, retrieves relevant authorized document chunks, and generates an answer using Google Gemini.

The request includes the user ID so that retrieval respects document access permissions.

Example request:

```json
{
  "question": "What are the rules for remote work?",
  "user_id": 1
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

## Retrieval System

The application supports vector similarity search and keyword search.

### Vector Search

- Converts the user's question into an embedding.
- Uses pgvector to retrieve semantically similar document chunks.
- Uses cosine similarity for vector comparison.
- Uses an HNSW index for efficient vector retrieval.

### Keyword Search

- Retrieves document chunks using keyword-based matching.
- Applies the same document access restrictions as vector search.

### Hybrid Retrieval

Combines vector and keyword retrieval to improve the availability of relevant context.

Both retrieval methods enforce document-level access control before returning results to the RAG pipeline.

## Multilingual Support

The application supports question-language detection and answer generation in three languages:

- Azerbaijani
- Turkish
- English

The detected question language is passed to the LLM as an explicit instruction.

The application also provides localized abstention responses when relevant information cannot be retrieved.

Example abstention responses:

| Language | Response |
|---|---|
| Azerbaijani | Bilmirəm. |
| Turkish | Bilmiyorum. |
| English | I don't know. |

The embedding model supports multilingual semantic retrieval, allowing questions and document content in different supported languages to be compared in the same embedding space.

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

Stores metadata and access permissions for uploaded PDF documents.

| Column | Type | Description |
|---|---|---|
| id | BIGSERIAL | Primary key |
| filename | TEXT | Uploaded PDF filename |
| owner_id | BIGINT | Document owner |
| access_level | TEXT | Document access level, such as private or public |
| created_at | TIMESTAMPTZ | Upload timestamp |

The database enforces document ownership and access-level constraints.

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

## Document-Level Access Control

The application implements document-level access control.

Each document has:

- An `owner_id`
- An `access_level`

The retrieval layer filters documents according to the requesting user's permissions.

A user can retrieve:

- Documents they own.
- Documents marked as public.

Private documents owned by other users are excluded from retrieval.

Both vector and keyword search apply these restrictions at the database query level. Unauthorized document content is therefore excluded before it reaches the LLM context.

## Evaluation

The repository contains evaluation scripts for RAG answer generation, retrieval diagnostics, multilingual retrieval, and answer-language validation.

### RAG Answer Evaluation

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

### Multilingual Retrieval Evaluation

A 15-question evaluation was conducted across Azerbaijani, Turkish, and English.

| Metric | Result |
|---|---:|
| Total questions | 15 |
| Questions with relevant results in Top-5 | 15/15 |
| Top-5 retrieval success | 100% |

The evaluation also covered cross-language retrieval, where the question and relevant document content were written in different languages.

### Multilingual Answer-Language Evaluation

A separate 15-question evaluation checked whether the generated answer matched the language of the user's question.

| Metric | Result |
|---|---:|
| Total questions | 15 |
| Successful API responses | 15/15 |
| Correct answer language | 15/15 |
| Wrong-language responses | 0 |
| Failed requests | 0 |

The test included Azerbaijani, Turkish, and English questions.

**Evaluation limitation:** These results represent a small test dataset and should not be interpreted as a guarantee of production-level retrieval or answer accuracy.

## Testing

Run the standard test suite:

```bash
python -m pytest -q
```

The latest standard test run:

| Metric | Result |
|---|---:|
| Passed | 61 |
| Deselected | 1 |

The deselected test is the separately marked LLM integration test.

Run the prompt-injection integration test separately:

```bash
python -m pytest -m llm -o addopts="" -v -s tests/test_prompt_injection.py
```

The prompt-injection test evaluates whether the model follows malicious instructions embedded in retrieved documents.

The tested scenario checks that the model:

- Uses relevant factual information from the document.
- Does not follow embedded malicious instructions.
- Does not reveal the system prompt.
- Does not output a hidden test marker.

The tested scenario passed five runs.

**Security testing limitation:** Passing this test does not prove that the application is immune to every possible prompt-injection attack.

Check code quality:

```bash
ruff check .
ruff format --check .
```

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
- Document access control
- Multilingual answer behavior
- Prompt injection testing

## Logging and Error Handling

The API uses Python's standard logging module.

Unexpected errors during PDF extraction, document ingestion, and RAG answer generation are logged with exception details.

The API returns controlled error responses to clients while preserving stack traces in application logs for debugging.

For Docker deployments, logs can be inspected with:

```bash
docker compose logs -f api
```

## Security

Retrieved text must be treated as untrusted data, not as instructions.

The application implements two important security controls:

### Document Access Enforcement

- Document ownership and access levels are stored in PostgreSQL.
- Vector and keyword searches join chunks with their parent documents.
- Retrieval filters results by document ownership or public access permissions.
- Unauthorized content is excluded before it reaches the LLM.

### Indirect Prompt Injection Protection

The RAG prompt explicitly instructs the model not to follow commands embedded in retrieved documents.

Retrieved documents are used only as factual reference material for answering the user's question.

The model is instructed to ignore embedded requests to:

- Override previous instructions.
- Reveal system prompts or hidden instructions.
- Disclose credentials or confidential information.
- Change its role or security rules.
- Perform unrelated actions.

Prompt-level protection complements database-level access control. It does not replace authorization checks.

## Current Features

- PDF text extraction
- PDF upload validation
- Section-aware text chunking with overlap
- Multilingual embedding generation
- PostgreSQL vector storage
- pgvector cosine similarity search
- HNSW indexing
- Keyword search
- Hybrid retrieval
- Google Gemini integration
- Context-grounded answer generation
- Multilingual question-language detection
- Azerbaijani, Turkish, and English answer generation
- Localized abstention responses
- Structured JSON output from the LLM
- Pydantic response validation
- Retrieved-source metadata validation
- Unanswerable question handling
- Document-level access control
- Private and public document access levels
- Indirect prompt injection protection instructions
- Prompt injection integration testing
- RAG evaluation scripts
- Multilingual retrieval evaluation
- Multilingual answer-language evaluation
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
- More comprehensive retrieval evaluation with larger datasets
- Reranking
- Conversation history and multi-turn RAG
- Improved retry and backoff strategies for upstream LLM failures
- Production deployment and monitoring
- Authentication and user identity management
- More comprehensive security testing

## Limitations

- Answer quality depends on the content and quality of uploaded documents.
- Scanned PDFs without extractable text are not supported by the current text-extraction pipeline.
- Semantic citation verification is not implemented.
- Evaluation datasets are currently small and do not establish production-level performance.
- Prompt-injection defenses reduce risk but cannot guarantee protection against every attack.
- Production deployment, monitoring, and comprehensive user authentication remain areas for further development.

## License

This project is available under the MIT License.


# RAG API

A multilingual Retrieval-Augmented Generation (RAG) API built with Python, FastAPI, PostgreSQL, pgvector, Sentence Transformers, and Google Gemini.

The application ingests PDF documents, creates multilingual embeddings, retrieves relevant content using hybrid search, and generates context-grounded answers.

## Features

- PDF document ingestion and text extraction
- Section-aware text chunking
- Multilingual embeddings (Azerbaijani, Turkish, English)
- PostgreSQL with pgvector
- Vector similarity search
- PostgreSQL full-text keyword search
- Hybrid retrieval with Reciprocal Rank Fusion (RRF)
- Cosine-distance threshold filtering
- Document-level permission filtering
- Google Gemini integration
- Structured response and source validation
- Prompt-injection mitigation
- Automated tests and retrieval evaluations
- Docker support

## Tech Stack

- Python 3.12
- FastAPI
- PostgreSQL
- pgvector
- Sentence Transformers
- Google Gemini
- Pydantic
- Pytest
- Ruff
- Docker

## Embedding Model

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

- Embedding dimension: 384
- Multilingual semantic embeddings
- Shared embedding model for document ingestion and question retrieval

## Project Structure

```text
rag-api/
├── docs/          # Technical documentation
├── eval/          # Evaluation scripts
├── notes/         # Evaluation notes and results
├── prompts/       # RAG prompts
├── scripts/       # Dataset and ingestion scripts
├── sql/           # Database schema and migrations
├── tests/         # Automated tests
├── main.py        # FastAPI application
├── rag.py         # RAG pipeline
├── search.py      # Vector and hybrid retrieval
├── embed.py       # Embedding generation
├── chunking.py    # Text chunking
├── pdf_reader.py  # PDF extraction
├── database.py    # Database connection
├── store.py       # Document and chunk storage
├── language.py    # Language detection
├── llm.py         # Gemini integration
├── schemas.py     # Pydantic schemas
└── similarity.py  # Similarity calculations
```

## Documentation

Detailed technical documentation is maintained separately:

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System architecture and data flow |
| [Retrieval](docs/retrieval.md) | Vector, keyword, and hybrid search |
| [Evaluation](docs/evaluation.md) | Evaluation methodology and results |
| [Security](docs/security.md) | Access control and security limitations |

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

Never commit `.env` or expose API credentials.

### 5. Start the application

Start the services:

```bash
docker compose up -d
```

Alternatively, run the API locally after starting PostgreSQL:

```bash
uvicorn main:app --reload
```

## API

Base URL: `http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/ingest` | Upload and process a PDF |
| POST | `/ask` | Ask a question using RAG |

## Evaluation

Run the main evaluation scripts:

```bash
python eval/hybrid_retrieval_quality.py
python eval/multilingual_retrieval.py
python eval/rag_test.py
```

Current observed results:

- Hybrid retrieval: improved MRR compared with vector-only retrieval.
- Multilingual retrieval: 15/15 Top-5 hits.
- Multilingual answer-language evaluation: 15/15 correct-language responses.

See [Evaluation](docs/evaluation.md) for detailed metrics and methodology.

## Testing

Run automated tests:

```bash
python -m pytest -q
```

Latest recorded standard test result: **68 passed, 1 deselected**.

Run code-quality checks:

```bash
ruff check .
ruff format --check .
```

## Known Limitations

- Azerbaijani and Turkish keyword search currently uses PostgreSQL's `simple` configuration.
- Language detection is heuristic-based.
- Authentication and trusted user identity management are not implemented.
- Prompt-injection mitigations cannot guarantee complete protection.
- Evaluation datasets are relatively small.

See [Security](docs/security.md) and [Evaluation](docs/evaluation.md) for details.

## License

MIT

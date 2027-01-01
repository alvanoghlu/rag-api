# RAG API

A multilingual Retrieval-Augmented Generation (RAG) API built with FastAPI, PostgreSQL, pgvector, and Google Gemini.

The system processes PDF documents, generates embeddings, retrieves relevant information, and generates context-based answers.

## Features

- PDF document ingestion and text extraction
- Text chunking and embedding generation
- Multilingual vector search
- PostgreSQL keyword search
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Gemini-powered answer generation
- Source-aware responses
- User-based document filtering
- Automated evaluation and testing

## Tech Stack

- **Language:** Python 3.12
- **API:** FastAPI
- **Database:** PostgreSQL + pgvector
- **Embeddings:** paraphrase-multilingual-MiniLM-L12-v2
- **LLM:** Google Gemini
- **Testing:** pytest
- **Code Quality:** Ruff
- **Infrastructure:** Docker

## Project Structure

```text
rag-api/
├── main.py
├── search.py
├── store.py
├── config.py
├── eval/
├── docs/
├── tests/
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/alvanoghlu/rag-api.git
cd rag-api
```

### 2. Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file:

```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ragdb
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 4. Start PostgreSQL

```bash
docker compose up -d
```

### 5. Start the API

```bash
uvicorn main:app --reload
```

API: `http://localhost:8000`

Swagger documentation: `http://localhost:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/ingest` | Upload and process PDF documents |
| POST | `/ask` | Ask questions about documents |

## Retrieval Evaluation

The multilingual Golden Set contains 30 questions: 25 answerable and 5 unanswerable.

Latest Top-5 source-level evaluation:

| Method | Recall@5 | MRR |
|---|---:|---:|
| Vector Search | 96% | 0.9333 |
| Keyword Search | 80% | 0.7000 |
| Hybrid Search | 100% | 0.8800 |

Five Hybrid retrieval cases were manually investigated. Four involved cross-lingual ranking, while one exposed a ranking and source-level metric limitation.

These metrics evaluate document retrieval, not exact answer-chunk retrieval or generated answer correctness.

Run the evaluation:

```bash
python eval/retrieval_evaluation.py
```

Detailed results and methodology are available in the evaluation documentation.

## Testing

```bash
pytest -q
ruff check .
ruff format --check .
```

## Documentation

For detailed technical explanations, see:

- [Architecture](docs/architecture.md)
- [Retrieval Methods](docs/retrieval.md)
- [Evaluation](docs/evaluation.md)
- [Security](docs/security.md)

## Future Improvements

- Cross-encoder reranking
- Chunk-level retrieval metrics
- Improved multilingual retrieval
- Expanded evaluation dataset
- Stronger authentication and authorization
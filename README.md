
# RAG API

A Retrieval-Augmented Generation (RAG) project built with Python, Sentence Transformers, PostgreSQL, and pgvector.

The project processes PDF documents, splits their content into smaller chunks, generates vector embeddings, stores them in PostgreSQL, and retrieves semantically relevant information using vector similarity search.

## Technologies Used

- Python 3.12
- Sentence Transformers
- paraphrase-multilingual-MiniLM-L12-v2
- NumPy
- PostgreSQL 16
- pgvector
- Psycopg 3
- Docker Compose
- Pytest
- Ruff

## Architecture

PDF Documents
    ↓
PDF Text Extraction
    ↓
Text Chunking
    ↓
Embedding Generation
    ↓
PostgreSQL + pgvector
    ↓
Semantic Search
    ↓
Retrieved Context

## Project Structure

rag-api/
│
├── data/
│   ├── pdfs/              # Input PDF documents (not tracked)
│   └── chunks.json        # Extracted text chunks
│
├── sql/
│   └── init.sql           # Database initialization
│
├── tests/
│   ├── test_chunking.py
│   └── test_similarity.py
│
├── chunking.py            # Text chunking logic
├── pdf_reader.py          # PDF text extraction
├── embed.py               # Embedding generation
├── similarity.py          # Vector similarity functions
├── store.py               # Store embeddings in PostgreSQL
├── search.py              # Semantic search
├── docker-compose.yml
├── requirements.txt
└── README.md

## Installation

Clone the repository:

```bash
git clone https://github.com/alvanoghlu/rag-api.git
cd rag-api
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## PDF Processing

Place your PDF documents inside:

```text
data/pdfs/
```

Extract text and create chunks:

```bash
python pdf_reader.py
```

The extracted chunks are saved in:

```text
data/chunks.json
```

The current chunking configuration uses:

- Chunk size: 500 characters
- Overlap: 50 characters

## Database Setup

Start PostgreSQL with pgvector:

```bash
docker compose up -d
```

Initialize the database:

```bash
docker compose exec -T db psql -U postgres -d ragdb < sql/init.sql
```

The database contains a `chunks` table with:

- id
- content
- source
- page
- embedding (VECTOR(384))

## Generate and Store Embeddings

Generate embeddings and store them in PostgreSQL:

```bash
python store.py
```

The project uses the multilingual MiniLM model to generate 384-dimensional embeddings.

The model must be available in the local Hugging Face cache because local-only loading is enabled.

## Semantic Search

Run semantic search:

```bash
python search.py
```

The search process:

1. Converts the user query into an embedding.
2. Compares it with stored embeddings.
3. Calculates cosine distance.
4. Retrieves the top 5 most relevant chunks.

## HNSW Index

The project supports approximate nearest neighbor search using an HNSW index.

Create the index:

```sql
CREATE INDEX chunks_embedding_hnsw_idx
ON chunks
USING hnsw (embedding vector_cosine_ops);
```

## Testing

Run tests:

```bash
python -m pytest -v
```

Check code quality:

```bash
ruff check .
ruff format --check .
```

## Current Features

- PDF text extraction
- Text chunking with overlap
- Multilingual embedding generation
- PostgreSQL vector storage
- Cosine similarity search
- HNSW indexing
- Unit testing

## Future Improvements

- RAG pipeline integration
- LLM-based answer generation
- FastAPI endpoints
- Metadata filtering
- Retrieval evaluation
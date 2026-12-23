# RAG API

A Retrieval-Augmented Generation (RAG) project built with Python, Sentence Transformers, PostgreSQL, pgvector, and Google Gemini.

The project extracts text from PDF documents, splits the content into meaningful chunks, generates multilingual vector embeddings, stores them in PostgreSQL, and retrieves relevant information using semantic search. Retrieved context is then passed to Google Gemini to generate grounded answers with source references.

## Technologies Used

- Python 3.12
- Sentence Transformers
- `paraphrase-multilingual-MiniLM-L12-v2`
- NumPy
- PostgreSQL 16
- pgvector
- Psycopg 3
- Docker Compose
- Google Gemini API (`google-genai`)
- python-dotenv
- Pytest
- Ruff

## Architecture

```text
PDF Documents
      |
      v
PDF Text Extraction
      |
      v
Section-Aware Text Chunking
      |
      v
Embedding Generation
      |
      v
PostgreSQL + pgvector
      |
      v
Semantic Search
      |
      v
Relevant Context Retrieval
      |
      v
RAG Pipeline
      |
      v
Google Gemini
      |
      v
Grounded Answer + Sources
```

## Project Structure

```text
rag-api/
|
|-- data/
|   `-- chunks.json
|
|-- eval/
|   `-- results_generation.json
|
|-- notes/
|   `-- rag_v1.md
|
|-- prompts/
|   `-- rag_v1.txt
|
|-- sql/
|   `-- init.sql
|
|-- tests/
|   |-- test_chunking.py
|   |-- test_rag.py
|   `-- test_similarity.py
|
|-- .gitignore
|-- chunking.py
|-- pdf_reader.py
|-- embed.py
|-- similarity.py
|-- store.py
|-- search.py
|-- llm.py
|-- rag.py
|-- eval_rag.py
|-- docker-compose.yml
|-- requirements.txt
`-- README.md
```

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

## Environment Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

The API key is loaded using `python-dotenv`.

**Important:** Never commit your `.env` file or expose your API key.

## PDF Processing

Place your PDF documents inside:

```text
data/pdfs/
```

Extract text and generate chunks:

```bash
python pdf_reader.py
```

The extracted chunks are saved in:

```text
data/chunks.json
```

### Chunking Configuration

The default chunking configuration uses:

- Chunk size: 500 characters
- Overlap: 50 characters
- Section-aware splitting for numbered document sections
- Word-boundary preservation
- Small trailing chunk merging

Section-aware chunking keeps related information together and helps improve retrieval quality.

## Database Setup

Start PostgreSQL with pgvector:

```bash
docker compose up -d
```

Initialize the database:

```bash
docker compose exec -T db psql -U postgres -d ragdb < sql/init.sql
```

The database contains a `chunks` table with the following columns:

- `id`
- `content`
- `source`
- `page`
- `embedding` (`VECTOR(384)`)

## Generate and Store Embeddings

Generate embeddings and store them in PostgreSQL:

```bash
python store.py
```

The project uses the multilingual MiniLM model to generate 384-dimensional embeddings.

The embedding model is loaded locally, so its files must be available in the local Hugging Face cache.

## Semantic Search

Run semantic search:

```bash
python search.py
```

The search process:

1. Converts the user query into an embedding.
2. Compares it with stored document embeddings.
3. Calculates cosine distance using pgvector.
4. Retrieves the top 5 most relevant chunks.

The database uses an HNSW index with cosine distance for approximate nearest neighbor search.

## RAG Pipeline

The RAG pipeline combines semantic retrieval with LLM-based answer generation.

The process:

1. Receives a user question.
2. Retrieves relevant document chunks from PostgreSQL.
3. Builds a context from the retrieved chunks.
4. Loads the system prompt from `prompts/rag_v1.txt`.
5. Sends the question and context to Google Gemini.
6. Returns the generated answer and source metadata.

The system prompt instructs the model to:

- Answer using only the retrieved context.
- Avoid inventing information.
- Return `I don't know.` when the context is insufficient.
- Include relevant source filenames and page numbers.

## LLM Integration

Google Gemini is integrated through the `google-genai` SDK.

Configuration is managed using environment variables:

- `GEMINI_API_KEY`
- `GEMINI_MODEL`

The current model is:

```text
gemini-3.5-flash-lite
```

The integration uses a low thinking level to reduce unnecessary reasoning overhead.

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

The evaluation results are saved in:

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
- XML character escaping
- Prompt loading
- RAG answer generation
- Input validation
- Vector similarity calculations

Latest test result: **22 tests passed.**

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
- Unit testing with Pytest
- Code quality checks with Ruff

## Future Improvements

- FastAPI REST endpoints
- Metadata filtering
- Improved retrieval evaluation
- Hybrid search (keyword + vector search)
- Reranking
- Conversation history and multi-turn RAG
- Dockerized application deployment
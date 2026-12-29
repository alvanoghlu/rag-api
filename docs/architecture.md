
# Architecture

## Overview

The RAG API consists of two primary pipelines:

1. Document ingestion
2. Question answering

The application uses FastAPI as its HTTP interface, PostgreSQL with pgvector as its storage and retrieval layer, Sentence Transformers for embeddings, and Google Gemini for answer generation.

## 1. Document Ingestion Pipeline

```text
PDF Upload
    |
    v
API Validation
    |
    v
PDF Text Extraction
    |
    v
Section-aware Chunking
    |
    v
Embedding Generation
    |
    v
PostgreSQL + pgvector
```

### Processing steps

1. The client uploads a PDF through `POST /ingest`.
2. The API validates the file type, size, signature, and document structure.
3. PyPDF extracts text from individual pages.
4. The chunking module splits extracted text into overlapping, section-aware chunks.
5. Sentence Transformers generates a 384-dimensional embedding for each chunk.
6. The application stores document metadata, ownership, access level, chunk content, page number, and embedding in PostgreSQL.

Each chunk is associated with its parent document through `document_id`.

## 2. Question Answering Pipeline

```text
User Question
    |
    v
Language Detection
    |
    v
Query Embedding
    |
    +-----------------------+
    |                       |
    v                       v
Vector Search          Keyword Search
    |                       |
    +-----------+-----------+
                |
                v
      Reciprocal Rank Fusion
                |
                v
       Cosine Distance Check
                |
                v
         Context Construction
                |
                v
          Google Gemini
                |
                v
       Structured Output
                |
                v
      Pydantic Validation
                |
                v
       Source Validation
                |
                v
          API Response
```

### Processing steps

1. The client submits a question and `user_id` through `POST /ask`.
2. The application detects the question language.
3. The embedding model converts the question into a vector.
4. Vector and keyword retrieval independently search authorized document chunks.
5. Reciprocal Rank Fusion combines the result rankings.
6. The RAG pipeline checks the cosine-distance threshold before sending context to the LLM.
7. Retrieved chunks are assembled into the prompt context.
8. Gemini generates a structured response.
9. Pydantic validates the response structure.
10. Source references are checked against retrieved chunks.
11. The API returns the validated answer and source metadata.

## 3. Database Model

### documents

The `documents` table stores document-level metadata.

Important fields:

- `id`: document identifier
- `filename`: uploaded filename
- `owner_id`: document owner
- `access_level`: private or public
- `created_at`: upload timestamp

### chunks

The `chunks` table stores extracted content and embeddings.

Important fields:

- `id`: chunk identifier
- `document_id`: parent document identifier
- `content`: extracted chunk text
- `source`: original filename
- `page`: source page number
- `embedding`: 384-dimensional vector

The `document_id` foreign key uses cascading deletion. Deleting a document also deletes its associated chunks.

## 4. Search Indexes

The database uses:

- pgvector for embedding storage and similarity search
- HNSW indexing for approximate nearest-neighbor vector retrieval
- PostgreSQL GIN indexes for full-text keyword retrieval

The schema also contains generated full-text search columns for the configured search languages.

## 5. Embedding Consistency

The application uses:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

The same model must be used for both document ingestion and question embedding.

Changing the embedding model requires regenerating stored document embeddings. Vectors produced by different embedding models must not be compared as if they belonged to the same embedding space.

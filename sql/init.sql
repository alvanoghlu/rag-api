CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    owner_id INTEGER NOT NULL,
    access_level TEXT NOT NULL DEFAULT 'private'
        CHECK (access_level IN ('private', 'public')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_owner_filename_unique
    ON documents (owner_id, filename);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    source TEXT,
    page INTEGER,
    embedding VECTOR(384),
    document_id BIGINT REFERENCES documents(id) ON DELETE CASCADE,
    tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(content, ''))
    ) STORED,
    tsv_english TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(content, ''))
    ) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv
    ON chunks USING GIN (tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_english
    ON chunks USING GIN (tsv_english);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id
    ON chunks (document_id);

cat > sql/init.sql <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    source TEXT,
    page INTEGER,
    embedding VECTOR(384)
);

ALTER TABLE chunks
ADD COLUMN IF NOT EXISTS document_id BIGINT;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chunks_document_id_fkey'
    ) THEN
        ALTER TABLE chunks
        ADD CONSTRAINT chunks_document_id_fkey
        FOREIGN KEY (document_id)
        REFERENCES documents(id)
        ON DELETE CASCADE;
    END IF;
END;
$$;

CREATE INDEX IF NOT EXISTS idx_chunks_document_id
ON chunks(document_id);

CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_filename_unique
ON documents(filename);
SQL
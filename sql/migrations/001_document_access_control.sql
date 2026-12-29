BEGIN;

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS owner_id INTEGER;

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS access_level TEXT;

UPDATE documents
SET owner_id = 1
WHERE owner_id IS NULL;

UPDATE documents
SET access_level = 'private'
WHERE access_level IS NULL;

ALTER TABLE documents
    ALTER COLUMN owner_id SET NOT NULL;

ALTER TABLE documents
    ALTER COLUMN access_level SET DEFAULT 'private';

ALTER TABLE documents
    ALTER COLUMN access_level SET NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'documents_access_level_check'
          AND conrelid = 'documents'::regclass
    ) THEN
        ALTER TABLE documents
            ADD CONSTRAINT documents_access_level_check
            CHECK (access_level IN ('private', 'public'));
    END IF;
END
$$;

DROP INDEX IF EXISTS idx_documents_filename_unique;

CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_owner_filename_unique
    ON documents (owner_id, filename);

COMMIT;

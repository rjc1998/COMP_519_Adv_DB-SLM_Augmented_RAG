-- Multi-corpus RAG database schema
--
-- all-mpnet-base-v2 produces 768-dimensional embeddings. The ingestion
-- pipeline will L2-normalize those vectors before insertion, allowing the
-- cosine-distance operator (<=>) to rank semantically similar chunks.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    text TEXT NOT NULL CHECK (length(btrim(text)) > 0),
    embedding vector(768) NOT NULL,
    source_date DATE NOT NULL,
    source_url TEXT NOT NULL,

    -- Corpus and external identifiers prevent unrelated datasets from leaking
    -- into one another during retrieval. For KEV, external_id is the CVE ID.
    corpus_key TEXT NOT NULL,
    external_id TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    -- These fields preserve enough provenance to explain a retrieved chunk.
    source_title TEXT NOT NULL,
    section_title TEXT,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),

    -- The preprocessing step computes this SHA-256 value after normalizing
    -- chunk text. Enforcing uniqueness provides a final exact-deduplication
    -- safeguard at the database boundary.
    content_hash CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Upgrade the earlier Resident Evil schema without deleting its rows. The
-- existing data remains queryable until the cybersecurity pilot is approved.
ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS corpus_key TEXT NOT NULL DEFAULT 'resident_evil',
    ADD COLUMN IF NOT EXISTS external_id TEXT NOT NULL DEFAULT 'legacy',
    ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

-- Earlier rows did not have an external document identifier. Source URL is a
-- stable per-page fallback and prevents their repeated chunk indexes from
-- colliding when the compound uniqueness rule is introduced.
UPDATE document_chunks
SET external_id = source_url
WHERE external_id = 'legacy';

ALTER TABLE document_chunks
    ALTER COLUMN external_id DROP DEFAULT;

ALTER TABLE document_chunks
    DROP CONSTRAINT IF EXISTS document_chunks_content_hash_key;

CREATE UNIQUE INDEX IF NOT EXISTS document_chunks_corpus_hash_uidx
    ON document_chunks (corpus_key, content_hash);

CREATE UNIQUE INDEX IF NOT EXISTS document_chunks_external_chunk_uidx
    ON document_chunks (corpus_key, external_id, chunk_index);

-- pgvector's HNSW index supports fast approximate nearest-neighbor search.
-- vector_cosine_ops matches the cosine-distance operator used by retrieval.
CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw_idx
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops);

-- Provenance indexes support ingestion audits and date-based validation.
CREATE INDEX IF NOT EXISTS document_chunks_source_date_idx
    ON document_chunks (source_date);

CREATE INDEX IF NOT EXISTS document_chunks_source_url_idx
    ON document_chunks (source_url);

CREATE INDEX IF NOT EXISTS document_chunks_corpus_key_idx
    ON document_chunks (corpus_key);

CREATE INDEX IF NOT EXISTS document_chunks_metadata_gin_idx
    ON document_chunks USING gin (metadata);

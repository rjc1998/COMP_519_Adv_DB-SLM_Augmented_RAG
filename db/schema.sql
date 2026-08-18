-- RAG Database v2 schema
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

    -- These fields preserve enough provenance to explain a retrieved chunk.
    source_title TEXT NOT NULL,
    section_title TEXT,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),

    -- The preprocessing step computes this SHA-256 value after normalizing
    -- chunk text. Enforcing uniqueness provides a final exact-deduplication
    -- safeguard at the database boundary.
    content_hash CHAR(64) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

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

-- Raw layer: original data, immutable, the single source of truth.
-- Chunks, vectors and tokenization results are derived data in separate tables and can be rebuilt from here at any time.

CREATE TABLE IF NOT EXISTS raw_posts (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source       TEXT        NOT NULL CHECK (source <> ''),       -- 'threads'、'chrome_bookmark'…
    external_id  TEXT        NOT NULL CHECK (external_id <> ''),  -- the source's own ID; for threads it is the post code
    url          TEXT        NOT NULL,                            -- original URL
    payload      JSONB       NOT NULL,                            -- the whole scraped item, stored as-is
    scraped_at   TIMESTAMPTZ NOT NULL,                            -- when it was scraped in the browser (from payload.scrapedAt)
    imported_at  TIMESTAMPTZ NOT NULL DEFAULT now(),              -- when it was imported into the database
    UNIQUE (source, external_id)                                  -- dedup; ID spaces of different sources are independent
);

-- Idempotent import (duplicates are skipped, the first stored version wins):
--   INSERT INTO raw_posts (source, external_id, url, payload, scraped_at)
--   VALUES (...)
--   ON CONFLICT (source, external_id) DO NOTHING;


-- ===== Derived layer: everything here can be rebuilt from raw_posts and dropped at any time =====

CREATE EXTENSION IF NOT EXISTS vector;

-- One "embedding build" is one run: it records which model and chunking strategy produced the vectors.
-- The query vector must be compared against vectors of the same run (same model); vectors from different models cannot be compared.
-- Building or extending a run happens in a single transaction, so a failure rolls everything back and never leaves a half-built run.
CREATE TABLE IF NOT EXISTS embedding_runs (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model           TEXT        NOT NULL,                 -- e.g. 'BAAI/bge-m3'
    chunk_strategy  TEXT        NOT NULL,                 -- e.g. 'text_v1'
    params          JSONB       NOT NULL DEFAULT '{}',    -- other parameters (normalization, batch size, ...)
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Each post is currently a single chunk (chunk_index = 0); long documents (bookmarks) will have several later.
CREATE TABLE IF NOT EXISTS chunks (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    post_id      BIGINT NOT NULL REFERENCES raw_posts(id) ON DELETE CASCADE,
    strategy     TEXT   NOT NULL,                         -- matches embedding_runs.chunk_strategy
    chunk_index  INT    NOT NULL DEFAULT 0,
    text         TEXT   NOT NULL,                         -- the text that is actually embedded
    UNIQUE (post_id, strategy, chunk_index)
);

-- vector(1024) is the dimension of bge-m3; a model with a different dimension needs another column or table.
-- A brute-force scan over a few hundred rows takes milliseconds and is exact, so no ANN index (add HNSW etc. at tens of thousands of rows).
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id  BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    run_id    BIGINT NOT NULL REFERENCES embedding_runs(id) ON DELETE CASCADE,
    vector    vector(1024) NOT NULL,
    PRIMARY KEY (chunk_id, run_id)
);
CREATE INDEX IF NOT EXISTS embeddings_run_idx ON embeddings (run_id);

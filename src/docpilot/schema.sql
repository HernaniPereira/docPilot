CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
 id BIGINT PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
 path TEXT UNIQUE NOT NULL,
 sha256 CHAR(64) NOT NULL,
 doc_type TEXT NOT NULL,    
 parser TEXT NOT NULL,
 created_at TIMESTAMPTZ,
 embedding_model TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'pending',
 error Text,
 ingested_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS chunks (
 id BIGINT PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
 doc_id BIGINT NOT NULL REFERENCES documents(id)  ON DELETE CASCADE,
 chunk_index int NOT NULL,
 content TEXT NOT NULL,
 embedding vector(1024) NOT NULL,
 page int,
 section TEXT,
 metadata JSONB NOT NULL DEFAULT '{}',
 UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
ON chunks USING hnsw (embedding vector_cosine_ops);

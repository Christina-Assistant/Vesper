-- Vesper knowledge base schema.
--
-- The API creates (and migrates) these tables automatically on startup; this file
-- is for creating them by hand. The CREATE TABLE statements below must stay
-- identical to CREATE_DOCUMENTS_TABLE / CREATE_CHUNKS_TABLE in src/knowledge.rs
-- (the unit test `schema_file_matches_code` enforces this).
--
-- Table collation is not pinned: it inherits the database default below. MySQL
-- 5.7.6+ is required for the ngram full-text parser.
--
-- Columns added by later versions (content_hash, updated_at, source_hash,
-- chunker_version, chunks.heading, chunks.created_at) and the source_hash /
-- title indexes are added to existing databases by the API on startup.

CREATE DATABASE IF NOT EXISTS vesper_knowledge
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_0900_ai_ci;

USE vesper_knowledge;

CREATE TABLE IF NOT EXISTS vesper_knowledge_documents (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    source VARCHAR(1024) NULL,
    source_hash CHAR(64) NULL,
    content_hash CHAR(64) NULL,
    chunker_version INT UNSIGNED NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY uq_vesper_knowledge_source_hash (source_hash),
    FULLTEXT KEY ft_vesper_knowledge_title (title) WITH PARSER ngram
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS vesper_knowledge_chunks (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    document_id BIGINT UNSIGNED NOT NULL,
    chunk_index INT UNSIGNED NOT NULL,
    heading VARCHAR(512) NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_vesper_knowledge_chunk (document_id, chunk_index),
    FULLTEXT KEY ft_vesper_knowledge_content (content) WITH PARSER ngram,
    CONSTRAINT fk_vesper_knowledge_document
        FOREIGN KEY (document_id)
        REFERENCES vesper_knowledge_documents (id)
        ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

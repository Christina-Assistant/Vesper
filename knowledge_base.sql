CREATE DATABASE IF NOT EXISTS vesper_knowledge
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_0900_ai_ci;

USE vesper_knowledge;

CREATE TABLE IF NOT EXISTS vesper_knowledge_documents (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    title VARCHAR(255) NOT NULL,
    source VARCHAR(1024) NULL,
    content_hash CHAR(64) NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (id)
) ENGINE=InnoDB
  DEFAULT CHARACTER SET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS vesper_knowledge_chunks (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    document_id BIGINT UNSIGNED NOT NULL,
    chunk_index INT UNSIGNED NOT NULL,
    heading VARCHAR(512) NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_vesper_knowledge_chunk (document_id, chunk_index),
    FULLTEXT KEY ft_vesper_knowledge_content (content) WITH PARSER ngram,
    CONSTRAINT fk_vesper_knowledge_document
        FOREIGN KEY (document_id)
        REFERENCES vesper_knowledge_documents (id)
        ON DELETE CASCADE
) ENGINE=InnoDB
  DEFAULT CHARACTER SET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;

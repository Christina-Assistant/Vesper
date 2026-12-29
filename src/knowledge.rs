use std::{
    collections::{HashMap, HashSet},
    fs,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{bail, Context, Result};
use reqwest::{redirect::Policy, Url};
use serde::Serialize;
use sha2::{Digest, Sha256};
use sqlx::{mysql::MySqlPoolOptions, MySql, MySqlPool, QueryBuilder, Row, Transaction};

const CHUNK_SIZE: usize = 800;
/// 相邻知识块之间的重叠字符数（超长句硬切和普通段落打包都会用到）。
const CHUNK_OVERLAP: usize = 100;
/// `heading` 列是 VARCHAR(512)（按字符计）。
const MAX_HEADING_CHARS: usize = 512;
/// 知识块正文首行 `[章节路径]` 前缀的最大字符数，避免很深的章节路径挤占正文。
const MAX_HEADING_PREFIX_CHARS: usize = 160;
/// 切块算法版本：修改切块逻辑时 +1，内容没变的旧文档重新导入时也会按新算法重切。
const CHUNKER_VERSION: u32 = 2;
/// 单条 INSERT 最多写入的知识块行数。
const CHUNK_INSERT_BATCH: usize = 200;
/// 检索词最大字符数：ngram 自然语言模式会把每个二元组当作 OR 词，太长的查询只会带来噪音。
const MAX_SEARCH_QUERY_CHARS: usize = 200;
/// 超过这个长度的查询不再做 `LIKE '%…%'` 全表扫描兜底。
const MAX_LIKE_QUERY_CHARS: usize = 64;
/// 标题命中在综合得分中的权重。
const TITLE_SCORE_WEIGHT: f64 = 0.5;
/// 参与标题加权的最多文档数。
const MAX_TITLE_CANDIDATES: i64 = 20;
const MAX_SOURCE_BYTES: usize = 1_000_000;
const MAX_DIRECTORY_FILES: usize = 50;
const MAX_REDIRECTS: usize = 5;

const DOCUMENTS_TABLE: &str = "vesper_knowledge_documents";
const CHUNKS_TABLE: &str = "vesper_knowledge_chunks";
const SOURCE_HASH_UNIQUE_INDEX: &str = "uq_vesper_knowledge_source_hash";
const SOURCE_HASH_PLAIN_INDEX: &str = "idx_vesper_knowledge_source_hash";
const TITLE_FULLTEXT_INDEX: &str = "ft_vesper_knowledge_title";

/// 新库建表语句。`knowledge_base.sql` 必须与这里保持一致（见单元测试
/// `schema_file_matches_code`）；排序规则不写死，沿用数据库默认值。
const CREATE_DOCUMENTS_TABLE: &str = "CREATE TABLE IF NOT EXISTS vesper_knowledge_documents (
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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4";

const CREATE_CHUNKS_TABLE: &str = "CREATE TABLE IF NOT EXISTS vesper_knowledge_chunks (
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
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4";

/// 旧库补列（幂等）：(表, 列, 列定义)。
const COLUMN_MIGRATIONS: &[(&str, &str, &str)] = &[
    (DOCUMENTS_TABLE, "content_hash", "CHAR(64) NULL"),
    (
        DOCUMENTS_TABLE,
        "updated_at",
        "TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP",
    ),
    (DOCUMENTS_TABLE, "source_hash", "CHAR(64) NULL"),
    (DOCUMENTS_TABLE, "chunker_version", "INT UNSIGNED NULL"),
    (CHUNKS_TABLE, "heading", "VARCHAR(512) NULL"),
    (
        CHUNKS_TABLE,
        "created_at",
        "TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP",
    ),
];

pub struct KnowledgeSource {
    pub title: String,
    pub source: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct KnowledgeChunk {
    /// 章节路径（如 "安装 › Linux"），用于检索展示和给知识块增加上下文。
    pub heading: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct StoredDocument {
    pub id: u64,
    pub chunks: usize,
    /// source 相同的文档再次导入时是覆盖更新，而不是新增。
    pub updated: bool,
    /// 再次导入时内容（和切块算法版本）都没变：只更新了标题，知识块原样保留。
    pub unchanged: bool,
}

#[derive(Debug, Serialize)]
pub struct KnowledgeDocumentSummary {
    pub id: u64,
    pub title: String,
    pub source: Option<String>,
    pub chunks: u64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Serialize)]
pub struct KnowledgeChunkView {
    pub chunk_index: u32,
    pub heading: Option<String>,
    pub content: String,
}

#[derive(Clone)]
pub struct KnowledgeStore {
    pool: MySqlPool,
    /// 标题 FULLTEXT 索引可用时才做标题加权检索。
    title_search: bool,
}

#[derive(Debug, Serialize)]
pub struct KnowledgeHit {
    pub document_id: u64,
    pub title: String,
    pub source: Option<String>,
    pub chunk_index: u32,
    pub heading: Option<String>,
    pub content: String,
    pub score: f64,
}

#[derive(Clone, Copy)]
enum SchemaObject<'a> {
    Column { table: &'a str, column: &'a str },
    Index { table: &'a str, index: &'a str },
}

impl KnowledgeStore {
    pub async fn connect(database_url: &str) -> Result<Self> {
        let pool = MySqlPoolOptions::new()
            .max_connections(5)
            .connect(database_url)
            .await
            .context("Failed to connect to MySQL knowledge database")?;
        let mut store = Self {
            pool,
            title_search: false,
        };
        store.title_search = store.initialize().await?;
        Ok(store)
    }

    /// 建表 + 旧库迁移。返回标题 FULLTEXT 索引是否可用。
    async fn initialize(&self) -> Result<bool> {
        sqlx::query(CREATE_DOCUMENTS_TABLE)
            .execute(&self.pool)
            .await
            .context("Failed to initialize knowledge documents table")?;
        sqlx::query(CREATE_CHUNKS_TABLE)
            .execute(&self.pool)
            .await
            .context("Failed to initialize knowledge chunks table")?;

        for &(table, column, definition) in COLUMN_MIGRATIONS {
            let statement = format!("ALTER TABLE `{table}` ADD COLUMN `{column}` {definition}");
            self.ensure_schema_object(SchemaObject::Column { table, column }, &statement)
                .await?;
        }

        // 旧文档回填 source_hash（与 `normalize_source` + `sha256_hex` 一致：去掉首尾空白后的 SHA-256）。
        sqlx::query(
            "UPDATE vesper_knowledge_documents
             SET source_hash = SHA2(TRIM(source), 256)
             WHERE source_hash IS NULL AND source IS NOT NULL AND TRIM(source) <> ''",
        )
        .execute(&self.pool)
        .await
        .context("Failed to backfill knowledge source hashes")?;
        self.ensure_source_hash_index().await?;

        let title_index = SchemaObject::Index {
            table: DOCUMENTS_TABLE,
            index: TITLE_FULLTEXT_INDEX,
        };
        let statement = format!(
            "ALTER TABLE `{DOCUMENTS_TABLE}` ADD FULLTEXT KEY `{TITLE_FULLTEXT_INDEX}` (title) WITH PARSER ngram"
        );
        match self.ensure_schema_object(title_index, &statement).await {
            Ok(()) => Ok(true),
            Err(error) => {
                eprintln!(
                    "warning: knowledge title FULLTEXT index is unavailable, title-weighted search disabled: {error:#}"
                );
                Ok(false)
            }
        }
    }

    /// `source_hash` 上优先建唯一索引（防止并发导入同一来源产生重复文档）；
    /// 旧库已经存在重复来源时不擅自删数据，只建普通索引并提示。
    async fn ensure_source_hash_index(&self) -> Result<()> {
        let unique = SchemaObject::Index {
            table: DOCUMENTS_TABLE,
            index: SOURCE_HASH_UNIQUE_INDEX,
        };
        let plain = SchemaObject::Index {
            table: DOCUMENTS_TABLE,
            index: SOURCE_HASH_PLAIN_INDEX,
        };
        if self.schema_object_exists(unique).await? {
            return Ok(());
        }
        let duplicate = sqlx::query(
            "SELECT source_hash FROM vesper_knowledge_documents
             WHERE source_hash IS NOT NULL
             GROUP BY source_hash HAVING COUNT(*) > 1
             LIMIT 1",
        )
        .fetch_optional(&self.pool)
        .await
        .context("Failed to check knowledge sources for duplicates")?;

        if duplicate.is_none() {
            let statement = format!(
                "ALTER TABLE `{DOCUMENTS_TABLE}` ADD UNIQUE KEY `{SOURCE_HASH_UNIQUE_INDEX}` (source_hash)"
            );
            self.ensure_schema_object(unique, &statement).await?;
            if self.schema_object_exists(plain).await? {
                let statement =
                    format!("ALTER TABLE `{DOCUMENTS_TABLE}` DROP INDEX `{SOURCE_HASH_PLAIN_INDEX}`");
                if let Err(error) = sqlx::query(&statement).execute(&self.pool).await {
                    eprintln!("warning: failed to drop redundant index {SOURCE_HASH_PLAIN_INDEX}: {error}");
                }
            }
            return Ok(());
        }

        eprintln!(
            "warning: {DOCUMENTS_TABLE} contains documents with duplicate sources; \
             skipping the unique index on source_hash. Delete the duplicates and restart \
             the API to enable it."
        );
        let statement = format!(
            "ALTER TABLE `{DOCUMENTS_TABLE}` ADD KEY `{SOURCE_HASH_PLAIN_INDEX}` (source_hash)"
        );
        self.ensure_schema_object(plain, &statement).await
    }

    async fn schema_object_exists(&self, object: SchemaObject<'_>) -> Result<bool> {
        let row = match object {
            SchemaObject::Column { table, column } => sqlx::query(
                "SELECT 1 AS found FROM information_schema.COLUMNS
                 WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? AND COLUMN_NAME = ?
                 LIMIT 1",
            )
            .bind(table)
            .bind(column)
            .fetch_optional(&self.pool)
            .await
            .with_context(|| format!("Failed to inspect column {table}.{column}"))?,
            SchemaObject::Index { table, index } => sqlx::query(
                "SELECT 1 AS found FROM information_schema.STATISTICS
                 WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? AND INDEX_NAME = ?
                 LIMIT 1",
            )
            .bind(table)
            .bind(index)
            .fetch_optional(&self.pool)
            .await
            .with_context(|| format!("Failed to inspect index {table}.{index}"))?,
        };
        Ok(row.is_some())
    }

    /// 不存在时执行 DDL。多个 API 实例同时启动时另一个实例可能已经加好了，
    /// 所以 DDL 失败后会再检查一次，已存在就视为成功。
    async fn ensure_schema_object(&self, object: SchemaObject<'_>, statement: &str) -> Result<()> {
        if self.schema_object_exists(object).await? {
            return Ok(());
        }
        if let Err(error) = sqlx::query(statement).execute(&self.pool).await {
            if self.schema_object_exists(object).await? {
                return Ok(());
            }
            return Err(error).with_context(|| format!("Failed to apply schema change: {statement}"));
        }
        Ok(())
    }

    pub async fn add_document(
        &self,
        title: &str,
        source: Option<&str>,
        content: &str,
    ) -> Result<StoredDocument> {
        let document = KnowledgeSource {
            title: title.to_owned(),
            source: source.map(str::to_owned),
            content: content.to_owned(),
        };
        let mut inserted = self.add_documents(&[document]).await?;
        Ok(inserted.remove(0))
    }

    /// 写入文档：
    /// - 同一 `source`（例如同一个 URL / 文件路径，去掉首尾空白后比较）再次导入时覆盖旧内容与知识块；
    ///   按 `source_hash` 加行锁查找，配合唯一索引避免并发导入产生重复文档；
    /// - 内容 SHA-256 和切块版本都没变时跳过重切，只更新标题；
    /// - 每个知识块带章节标题（`heading` 列 + 内容首行 `[章节路径]`），便于检索与展示；
    /// - 知识块分批多行 INSERT。
    pub async fn add_documents(&self, documents: &[KnowledgeSource]) -> Result<Vec<StoredDocument>> {
        let mut transaction = self.pool.begin().await?;
        let mut stored = Vec::with_capacity(documents.len());
        for document in documents {
            let source = normalize_source(document.source.as_deref());
            let source_hash = source.map(sha256_hex);
            let content_hash = sha256_hex(&document.content);
            let existing = match source_hash.as_deref() {
                Some(hash) => sqlx::query(
                    "SELECT d.id, d.content_hash, d.chunker_version,
                            CAST((SELECT COUNT(*) FROM vesper_knowledge_chunks c WHERE c.document_id = d.id) AS SIGNED) AS chunks
                     FROM vesper_knowledge_documents d
                     WHERE d.source_hash = ?
                     ORDER BY d.id
                     LIMIT 1
                     FOR UPDATE",
                )
                .bind(hash)
                .fetch_optional(&mut *transaction)
                .await?,
                None => None,
            };

            if let Some(row) = existing {
                let document_id: u64 = row.try_get("id")?;
                let old_hash: Option<String> = row.try_get("content_hash")?;
                let old_version: Option<u32> = row.try_get("chunker_version")?;
                let old_chunks: i64 = row.try_get("chunks")?;
                if old_hash.as_deref() == Some(content_hash.as_str())
                    && old_version == Some(CHUNKER_VERSION)
                {
                    // 内容没变：只同步标题（值相同时 MySQL 不会改动行，updated_at 也不变）。
                    sqlx::query("UPDATE vesper_knowledge_documents SET title = ? WHERE id = ?")
                        .bind(&document.title)
                        .bind(document_id)
                        .execute(&mut *transaction)
                        .await?;
                    stored.push(StoredDocument {
                        id: document_id,
                        chunks: old_chunks.max(0) as usize,
                        updated: true,
                        unchanged: true,
                    });
                    continue;
                }

                let chunks = split_into_chunks(&document.content);
                sqlx::query(
                    "UPDATE vesper_knowledge_documents
                     SET title = ?, source = ?, content_hash = ?, chunker_version = ?,
                         updated_at = CURRENT_TIMESTAMP
                     WHERE id = ?",
                )
                .bind(&document.title)
                .bind(source)
                .bind(&content_hash)
                .bind(CHUNKER_VERSION)
                .bind(document_id)
                .execute(&mut *transaction)
                .await?;
                sqlx::query("DELETE FROM vesper_knowledge_chunks WHERE document_id = ?")
                    .bind(document_id)
                    .execute(&mut *transaction)
                    .await?;
                insert_chunks(&mut transaction, document_id, &chunks).await?;
                stored.push(StoredDocument {
                    id: document_id,
                    chunks: chunks.len(),
                    updated: true,
                    unchanged: false,
                });
            } else {
                let chunks = split_into_chunks(&document.content);
                let result = sqlx::query(
                    "INSERT INTO vesper_knowledge_documents
                        (title, source, source_hash, content_hash, chunker_version)
                     VALUES (?, ?, ?, ?, ?)",
                )
                .bind(&document.title)
                .bind(source)
                .bind(source_hash.as_deref())
                .bind(&content_hash)
                .bind(CHUNKER_VERSION)
                .execute(&mut *transaction)
                .await?;
                let document_id = result.last_insert_id();
                insert_chunks(&mut transaction, document_id, &chunks).await?;
                stored.push(StoredDocument {
                    id: document_id,
                    chunks: chunks.len(),
                    updated: false,
                    unchanged: false,
                });
            }
        }
        transaction.commit().await?;
        Ok(stored)
    }

    pub async fn delete_document(&self, document_id: u64) -> Result<bool> {
        let result = sqlx::query("DELETE FROM vesper_knowledge_documents WHERE id = ?")
            .bind(document_id)
            .execute(&self.pool)
            .await?;
        Ok(result.rows_affected() > 0)
    }

    pub async fn list_documents(&self) -> Result<Vec<KnowledgeDocumentSummary>> {
        let rows = sqlx::query(
            "SELECT d.id, d.title, d.source,
                    CAST(UNIX_TIMESTAMP(d.created_at) AS SIGNED) AS created_at,
                    CAST(UNIX_TIMESTAMP(d.updated_at) AS SIGNED) AS updated_at,
                    CAST((SELECT COUNT(*) FROM vesper_knowledge_chunks c WHERE c.document_id = d.id) AS SIGNED) AS chunks
             FROM vesper_knowledge_documents d
             ORDER BY d.updated_at DESC, d.id DESC
             LIMIT 500",
        )
        .fetch_all(&self.pool)
        .await
        .context("Failed to list knowledge documents")?;

        rows.into_iter()
            .map(|row| {
                Ok(KnowledgeDocumentSummary {
                    id: row.try_get("id")?,
                    title: row.try_get("title")?,
                    source: row.try_get("source")?,
                    chunks: row.try_get::<i64, _>("chunks")?.max(0) as u64,
                    created_at: row.try_get("created_at")?,
                    updated_at: row.try_get("updated_at")?,
                })
            })
            .collect()
    }

    pub async fn get_document(
        &self,
        document_id: u64,
    ) -> Result<Option<(KnowledgeDocumentSummary, Vec<KnowledgeChunkView>)>> {
        let row = sqlx::query(
            "SELECT d.id, d.title, d.source,
                    CAST(UNIX_TIMESTAMP(d.created_at) AS SIGNED) AS created_at,
                    CAST(UNIX_TIMESTAMP(d.updated_at) AS SIGNED) AS updated_at,
                    CAST((SELECT COUNT(*) FROM vesper_knowledge_chunks c WHERE c.document_id = d.id) AS SIGNED) AS chunks
             FROM vesper_knowledge_documents d
             WHERE d.id = ?",
        )
        .bind(document_id)
        .fetch_optional(&self.pool)
        .await
        .context("Failed to read knowledge document")?;
        let Some(row) = row else {
            return Ok(None);
        };
        let summary = KnowledgeDocumentSummary {
            id: row.try_get("id")?,
            title: row.try_get("title")?,
            source: row.try_get("source")?,
            chunks: row.try_get::<i64, _>("chunks")?.max(0) as u64,
            created_at: row.try_get("created_at")?,
            updated_at: row.try_get("updated_at")?,
        };

        let rows = sqlx::query(
            "SELECT chunk_index, heading, content
             FROM vesper_knowledge_chunks
             WHERE document_id = ?
             ORDER BY chunk_index ASC",
        )
        .bind(document_id)
        .fetch_all(&self.pool)
        .await
        .context("Failed to read knowledge chunks")?;
        let chunks = rows
            .into_iter()
            .map(|row| {
                Ok(KnowledgeChunkView {
                    chunk_index: row.try_get("chunk_index")?,
                    heading: row.try_get("heading")?,
                    content: row.try_get("content")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some((summary, chunks)))
    }

    /// 检索：
    /// 1. 正文 ngram FULLTEXT（自然语言模式），多取一些候选；
    /// 2. 标题 FULLTEXT 命中的文档给其知识块加权，候选不够时补上这些文档的首个知识块；
    /// 3. 都没命中且查询较短时，退回 `LIKE` 子串匹配（单字查询等 ngram 无法命中的情况）。
    pub async fn search(&self, query: &str, limit: u8) -> Result<Vec<KnowledgeHit>> {
        let query = sanitize_search_query(query);
        let limit = usize::from(limit);
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let candidate_limit = (limit * 2).min(100).max(limit) as i64;
        let rows = sqlx::query(
            "SELECT d.id AS document_id, d.title, d.source, c.chunk_index, c.heading, c.content,
                    MATCH(c.content) AGAINST (? IN NATURAL LANGUAGE MODE) AS score
             FROM vesper_knowledge_chunks c
             JOIN vesper_knowledge_documents d ON d.id = c.document_id
             WHERE MATCH(c.content) AGAINST (? IN NATURAL LANGUAGE MODE)
             ORDER BY score DESC, c.chunk_index ASC
             LIMIT ?",
        )
        .bind(&query)
        .bind(&query)
        .bind(candidate_limit)
        .fetch_all(&self.pool)
        .await
        .context("Failed to search the MySQL knowledge base")?;
        let mut hits = rows
            .into_iter()
            .map(map_hit)
            .collect::<Result<Vec<_>>>()?;

        if self.title_search {
            // 标题加权只是锦上添花：失败时记录日志，仍返回正文检索结果。
            match self.title_scores(&query).await {
                Ok(title_scores) if !title_scores.is_empty() => {
                    apply_title_scores(&mut hits, &title_scores);
                    if hits.len() < limit {
                        let present: HashSet<u64> = hits.iter().map(|hit| hit.document_id).collect();
                        let missing: Vec<u64> = title_scores
                            .iter()
                            .map(|(id, _)| *id)
                            .filter(|id| !present.contains(id))
                            .take(limit - hits.len())
                            .collect();
                        match self.leading_chunks(&missing).await {
                            Ok(mut extra) => {
                                apply_title_scores(&mut extra, &title_scores);
                                hits.extend(extra);
                            }
                            Err(error) => {
                                eprintln!("warning: knowledge title search failed: {error:#}")
                            }
                        }
                    }
                }
                Ok(_) => {}
                Err(error) => eprintln!("warning: knowledge title search failed: {error:#}"),
            }
        }
        sort_hits(&mut hits);
        hits.truncate(limit);

        if hits.is_empty() && char_len(&query) <= MAX_LIKE_QUERY_CHARS {
            let pattern = format!("%{}%", escape_like(&query));
            let rows = sqlx::query(
                "SELECT d.id AS document_id, d.title, d.source, c.chunk_index, c.heading, c.content,
                        0E0 AS score
                 FROM vesper_knowledge_chunks c
                 JOIN vesper_knowledge_documents d ON d.id = c.document_id
                 WHERE c.content LIKE ? OR d.title LIKE ?
                 ORDER BY (d.title LIKE ?) DESC, d.updated_at DESC, d.id DESC, c.chunk_index ASC
                 LIMIT ?",
            )
            .bind(&pattern)
            .bind(&pattern)
            .bind(&pattern)
            .bind(limit as i64)
            .fetch_all(&self.pool)
            .await
            .context("Failed to run fallback knowledge search")?;
            hits = rows.into_iter().map(map_hit).collect::<Result<Vec<_>>>()?;
        }
        Ok(hits)
    }

    /// 标题 FULLTEXT 得分（按得分降序）。
    async fn title_scores(&self, query: &str) -> Result<Vec<(u64, f64)>> {
        let rows = sqlx::query(
            "SELECT id, MATCH(title) AGAINST (? IN NATURAL LANGUAGE MODE) AS score
             FROM vesper_knowledge_documents
             WHERE MATCH(title) AGAINST (? IN NATURAL LANGUAGE MODE)
             ORDER BY score DESC
             LIMIT ?",
        )
        .bind(query)
        .bind(query)
        .bind(MAX_TITLE_CANDIDATES)
        .fetch_all(&self.pool)
        .await
        .context("Failed to search knowledge titles")?;
        rows.into_iter()
            .map(|row| Ok((row.try_get::<u64, _>("id")?, row.try_get::<f64, _>("score")?)))
            .collect()
    }

    /// 指定文档的首个知识块（基础得分 0，由标题得分加权）。
    async fn leading_chunks(&self, document_ids: &[u64]) -> Result<Vec<KnowledgeHit>> {
        if document_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut builder = QueryBuilder::<MySql>::new(
            "SELECT d.id AS document_id, d.title, d.source, c.chunk_index, c.heading, c.content,
                    0E0 AS score
             FROM vesper_knowledge_chunks c
             JOIN vesper_knowledge_documents d ON d.id = c.document_id
             WHERE c.chunk_index = 0 AND d.id IN (",
        );
        {
            let mut separated = builder.separated(", ");
            for id in document_ids {
                separated.push_bind(*id);
            }
        }
        builder.push(")");
        let rows = builder
            .build()
            .fetch_all(&self.pool)
            .await
            .context("Failed to read leading knowledge chunks")?;
        rows.into_iter().map(map_hit).collect()
    }
}

fn map_hit(row: sqlx::mysql::MySqlRow) -> Result<KnowledgeHit> {
    Ok(KnowledgeHit {
        document_id: row.try_get("document_id")?,
        title: row.try_get("title")?,
        source: row.try_get("source")?,
        chunk_index: row.try_get("chunk_index")?,
        heading: row.try_get("heading")?,
        content: row.try_get("content")?,
        score: row.try_get("score")?,
    })
}

/// 来源统一去掉首尾空白；空来源视为没有来源。
fn normalize_source(source: Option<&str>) -> Option<&str> {
    source.map(str::trim).filter(|source| !source.is_empty())
}

/// 清洗检索词：控制字符换成空格、折叠空白、截断到 `MAX_SEARCH_QUERY_CHARS` 个字符。
fn sanitize_search_query(query: &str) -> String {
    let cleaned: String = query
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, MAX_SEARCH_QUERY_CHARS)
        .trim_end()
        .to_owned()
}

fn apply_title_scores(hits: &mut [KnowledgeHit], title_scores: &[(u64, f64)]) {
    let scores: HashMap<u64, f64> = title_scores.iter().copied().collect();
    for hit in hits {
        if let Some(score) = scores.get(&hit.document_id) {
            hit.score += TITLE_SCORE_WEIGHT * score;
        }
    }
}

fn sort_hits(hits: &mut [KnowledgeHit]) {
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.document_id.cmp(&b.document_id))
            .then(a.chunk_index.cmp(&b.chunk_index))
    });
}

fn escape_like(query: &str) -> String {
    query
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

/// 知识块正文：章节路径写进首行 `[章节路径]`（过长时保留最具体的末尾部分），
/// FULLTEXT 检索和训练时都能带上上下文。
fn stored_chunk_content(heading: Option<&str>, content: &str) -> String {
    match heading {
        Some(heading) => format!(
            "[{}]\n{content}",
            truncate_chars_keep_end(heading, MAX_HEADING_PREFIX_CHARS)
        ),
        None => content.to_owned(),
    }
}

async fn insert_chunks(
    transaction: &mut Transaction<'_, MySql>,
    document_id: u64,
    chunks: &[KnowledgeChunk],
) -> Result<()> {
    for (batch_index, batch) in chunks.chunks(CHUNK_INSERT_BATCH).enumerate() {
        let offset = batch_index * CHUNK_INSERT_BATCH;
        let rows: Vec<(u32, Option<String>, String)> = batch
            .iter()
            .enumerate()
            .map(|(index, chunk)| {
                let heading = chunk
                    .heading
                    .as_deref()
                    .map(str::trim)
                    .filter(|heading| !heading.is_empty());
                (
                    (offset + index) as u32,
                    heading.map(|heading| truncate_chars(heading, MAX_HEADING_CHARS)),
                    stored_chunk_content(heading, &chunk.content),
                )
            })
            .collect();
        let mut builder = QueryBuilder::<MySql>::new(
            "INSERT INTO vesper_knowledge_chunks (document_id, chunk_index, heading, content) ",
        );
        builder.push_values(rows, |mut row, (chunk_index, heading, content)| {
            row.push_bind(document_id)
                .push_bind(chunk_index)
                .push_bind(heading)
                .push_bind(content);
        });
        builder
            .build()
            .execute(&mut **transaction)
            .await
            .context("Failed to insert knowledge chunks")?;
    }
    Ok(())
}

fn sha256_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

pub fn read_local_sources(
    root: &Path,
    requested_path: &str,
) -> Result<Vec<KnowledgeSource>> {
    if requested_path.trim().is_empty() {
        bail!("path must not be empty");
    }

    let root = fs::canonicalize(root).context("failed to resolve ingestion root")?;
    let requested = Path::new(requested_path);
    let candidate = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        root.join(requested)
    };
    let resolved = fs::canonicalize(candidate).context("requested path does not exist")?;
    ensure_within_root(&root, &resolved)?;

    let mut files = Vec::new();
    if resolved.is_file() {
        if !is_supported_file(&resolved) {
            bail!("only .txt, .md, .markdown, .html, and .htm files are supported");
        }
        files.push(resolved);
    } else if resolved.is_dir() {
        collect_supported_files(&resolved, &mut files)?;
        if files.is_empty() {
            bail!("directory contains no supported files");
        }
    } else {
        bail!("path must be a regular file or directory");
    }
    if files.len() > MAX_DIRECTORY_FILES {
        bail!("a single import is limited to 50 files");
    }

    let mut sources = Vec::with_capacity(files.len());
    for path in files {
        let metadata = fs::metadata(&path).context("failed to inspect source file")?;
        if metadata.len() > MAX_SOURCE_BYTES as u64 {
            bail!("source file exceeds the 1 MiB limit");
        }
        let raw = fs::read_to_string(&path).context("source file must be UTF-8 text")?;
        let file_name = path
            .file_name()
            .context("source file has no filename")?
            .to_string_lossy()
            .into_owned();
        let (title, content) = if is_html_file(&path) {
            let content = html_to_text(&raw);
            let title = extract_html_title(&raw).unwrap_or_else(|| strip_markdown_extension(&file_name));
            (title, content)
        } else {
            let content = raw.trim_start_matches('\u{feff}').trim().to_owned();
            let title = markdown_title(&content).unwrap_or_else(|| strip_markdown_extension(&file_name));
            (title, content)
        };
        if content.trim().is_empty() || content.len() > MAX_SOURCE_BYTES {
            bail!("source text must contain 1 to 1000000 bytes");
        }

        let source = path
            .strip_prefix(&root)
            .context("source path is outside the ingestion root")?
            .to_string_lossy()
            .replace('\\', "/");
        sources.push(KnowledgeSource {
            title: truncate_chars(&title, 255),
            source: Some(source),
            content,
        });
    }
    Ok(sources)
}

fn strip_markdown_extension(file_name: &str) -> String {
    let lower = file_name.to_ascii_lowercase();
    for extension in [".markdown", ".md", ".txt", ".html", ".htm"] {
        if lower.ends_with(extension) {
            return file_name[..file_name.len() - extension.len()].trim().to_owned();
        }
    }
    file_name.to_owned()
}

/// 文档首行的 `# 标题` 当作标题。
fn markdown_title(content: &str) -> Option<String> {
    for line in content.lines().take(5) {
        if let Some((_, title)) = parse_markdown_heading(line) {
            return Some(title);
        }
        if !line.trim().is_empty() {
            return None;
        }
    }
    None
}

pub async fn fetch_web_source(requested_url: &str) -> Result<KnowledgeSource> {
    let mut url = Url::parse(requested_url.trim()).context("invalid webpage URL")?;
    for redirect_count in 0..=MAX_REDIRECTS {
        let address = validate_public_url(&url).await?;
        let host = url.host_str().context("URL has no host")?.to_owned();
        // 总超时要覆盖「连接 + TLS + 读完整个响应体」：经本机加速器访问 GitHub 时
        // 吞吐可能只有 ~20KB/s，一个几百 KB 的仓库页下载就要几十秒，20 秒会误判超时。
        // 默认不走系统 / 环境变量代理：经代理访问时，上面固定解析到的公网 IP 不再生效，
        // SSRF 校验会被绕过。确实需要代理才能访问外网时设置 VESPER_INGEST_USE_PROXY=1。
        let mut builder = reqwest::Client::builder();
        if !env_flag("VESPER_INGEST_USE_PROXY") {
            builder = builder.no_proxy();
        }
        let client = builder
            .redirect(Policy::none())
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(120))
            .user_agent("Vesper-Knowledge-Importer/1.0")
            .resolve(&host, address)
            .build()?;
        let mut response = match client
            .get(url.clone())
            .header(
                reqwest::header::ACCEPT,
                "text/html,text/plain;q=0.9,text/markdown;q=0.8",
            )
            .send()
            .await
        {
            Ok(response) => response,
            Err(error) => {
                let detail = format!("{error:#}");
                let lower = detail.to_ascii_lowercase();
                if lower.contains("unknownissuer") || lower.contains("certificate") || lower.contains("tls") {
                    bail!(
                        "failed to fetch webpage: {detail}（HTTPS 证书校验失败：本机可能开启了代理/加速器的 HTTPS 拦截，例如 SteamTools/Watt Toolkit、Fiddler、杀毒软件等，系统证书不被当前客户端信任；请关闭对应工具的 HTTPS 拦截，或改用其他可访问的来源）"
                    );
                }
                return Err(error).context("failed to fetch webpage");
            }
        };

        if response.status().is_redirection() {
            if redirect_count == MAX_REDIRECTS {
                bail!("webpage exceeded the redirect limit");
            }
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .context("redirect response did not include a valid location")?;
            url = url.join(location).context("invalid redirect URL")?;
            continue;
        }
        response
            .error_for_status_ref()
            .context("webpage returned an error status")?;

        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string();
        let lower_type = content_type.to_ascii_lowercase();
        let is_html = lower_type.starts_with("text/html");
        let is_text = lower_type.starts_with("text/plain") || lower_type.starts_with("text/markdown");
        if !is_html && !is_text {
            bail!("webpage must return text/html, text/plain, or text/markdown");
        }

        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.context("failed to read webpage")? {
            if body.len() + chunk.len() > MAX_SOURCE_BYTES {
                bail!("webpage exceeds the 1 MiB limit");
            }
            body.extend_from_slice(&chunk);
        }
        let raw = decode_http_body(&body, &content_type, is_html);
        let content = if is_html {
            html_to_text(&raw)
        } else {
            raw.trim_start_matches('\u{feff}').trim().to_owned()
        };
        if content.trim().is_empty() {
            bail!("webpage contains no readable text (it may require JavaScript rendering)");
        }

        let title = if is_html {
            extract_html_title(&raw)
        } else {
            markdown_title(&content)
        }
        .unwrap_or_else(|| title_from_url(&url));
        return Ok(KnowledgeSource {
            title: truncate_chars(&title, 255),
            source: Some(url.to_string()),
            content,
        });
    }
    bail!("webpage exceeded the redirect limit")
}

fn title_from_url(url: &Url) -> String {
    let path_title = url
        .path_segments()
        .and_then(|segments| segments.filter(|segment| !segment.is_empty()).last())
        .map(|segment| segment.trim_end_matches(".html").trim_end_matches(".htm"))
        .filter(|segment| !segment.is_empty() && !segment.chars().all(|c| c.is_ascii_digit()))
        .map(str::to_owned);
    path_title
        .or_else(|| url.host_str().map(str::to_owned))
        .unwrap_or_else(|| "webpage".to_owned())
}

fn decode_http_body(body: &[u8], content_type: &str, is_html: bool) -> String {
    let header_charset = content_type.split(';').skip(1).find_map(|part| {
        let part = part.trim();
        let (key, value) = part.split_once('=')?;
        if key.trim().eq_ignore_ascii_case("charset") {
            Some(value.trim().trim_matches('"').trim_matches('\'').to_owned())
        } else {
            None
        }
    });
    let charset = header_charset.or_else(|| {
        if is_html {
            detect_meta_charset(body)
        } else {
            None
        }
    });
    let encoding = charset
        .as_deref()
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8);
    let (text, _, _) = encoding.decode(body);
    text.into_owned()
}

fn detect_meta_charset(body: &[u8]) -> Option<String> {
    let head = String::from_utf8_lossy(&body[..body.len().min(4096)]).to_ascii_lowercase();
    let pos = head.find("charset=")? + "charset=".len();
    let rest = &head[pos..];
    let label: String = rest
        .trim_start_matches(['"', '\''])
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    if label.is_empty() {
        None
    } else {
        Some(label)
    }
}

/// 是否允许导入本机 / 内网地址（默认关闭，防 SSRF）。
/// 本地个人使用时，如果要导入 localhost、局域网、Tailscale（100.x）或 Clash fake-ip（198.18.x）
/// 地址，设置 VESPER_INGEST_ALLOW_PRIVATE_URLS=1 即可放行。
fn allow_private_urls() -> bool {
    env_flag("VESPER_INGEST_ALLOW_PRIVATE_URLS")
}

fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name)
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

async fn validate_public_url(url: &Url) -> Result<SocketAddr> {
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        bail!("only public HTTP(S) URLs without embedded credentials are supported");
    }
    let host = url.host_str().context("URL has no host")?;
    let port = url.port_or_known_default().context("URL has no port")?;
    let addresses = tokio::net::lookup_host((host, port))
        .await
        .context("failed to resolve webpage host")?
        .collect::<Vec<_>>();
    if addresses.is_empty() {
        bail!("failed to resolve webpage host {host}");
    }
    if !allow_private_urls() {
        let blocked = addresses
            .iter()
            .map(|address| address.ip())
            .filter(|ip| !is_public_ip(*ip))
            .collect::<Vec<_>>();
        if !blocked.is_empty() {
            let resolved = blocked
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "webpage host {host} resolves to non-public address ({resolved}). \
                 默认只允许抓取公网地址；如果要导入本机/内网/代理 fake-ip 地址，\
                 请在启动 API 时设置环境变量 VESPER_INGEST_ALLOW_PRIVATE_URLS=1"
            );
        }
    }
    Ok(addresses[0])
}

fn is_public_ip(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => {
            let [first, second, third, _] = address.octets();
            !(address.is_private()
                || address.is_loopback()
                || address.is_link_local()
                || address.is_broadcast()
                || address.is_multicast()
                || address.is_unspecified()
                || first == 0
                || first >= 224
                || (first == 100 && (64..=127).contains(&second))
                || (first == 192 && second == 0 && (third == 0 || third == 2))
                || (first == 198
                    && (second == 18 || second == 19 || (second == 51 && third == 100)))
                || (first == 203 && second == 0 && third == 113))
        }
        IpAddr::V6(address) => {
            if let Some(embedded) = embedded_ipv4(&address) {
                return is_public_ip(IpAddr::V4(embedded));
            }
            let segments = address.segments();
            !(address.is_loopback()
                || address.is_unspecified()
                || address.is_multicast()
                // fc00::/7 唯一本地地址
                || (segments[0] & 0xfe00) == 0xfc00
                // fe80::/10 链路本地、fec0::/10 站点本地（已废弃）
                || (segments[0] & 0xffc0) == 0xfe80
                || (segments[0] & 0xffc0) == 0xfec0
                // 2001:db8::/32 文档地址
                || (segments[0] == 0x2001 && segments[1] == 0x0db8)
                // 2001::/32 Teredo：隧道两端地址都可能指向内网，整体拒绝
                || (segments[0] == 0x2001 && segments[1] == 0)
                // 64:ff9b::/96 之外的 NAT64 前缀（如本地使用的 64:ff9b:1::/48）
                || (segments[0] == 0x0064 && segments[1] == 0xff9b)
                // 100::/64 丢弃前缀
                || (segments[0] == 0x0100 && segments[1..4] == [0, 0, 0]))
        }
    }
}

/// 内嵌 IPv4 的 IPv6 地址形式，返回内嵌的 IPv4 以便按 IPv4 规则检查：
/// IPv4-mapped `::ffff:a.b.c.d`、IPv4-translated `::ffff:0:a.b.c.d`、
/// IPv4-compatible `::a.b.c.d`（`::` 与 `::1` 除外）、NAT64 `64:ff9b::a.b.c.d`、6to4 `2002:aabb:ccdd::/48`。
fn embedded_ipv4(address: &Ipv6Addr) -> Option<Ipv4Addr> {
    let s = address.segments();
    let v4 = |high: u16, low: u16| {
        Ipv4Addr::new((high >> 8) as u8, high as u8, (low >> 8) as u8, low as u8)
    };
    if s[..5] == [0, 0, 0, 0, 0] && s[5] == 0xffff {
        return Some(v4(s[6], s[7]));
    }
    if s[..4] == [0, 0, 0, 0] && s[4] == 0xffff && s[5] == 0 {
        return Some(v4(s[6], s[7]));
    }
    if s[..6] == [0, 0, 0, 0, 0, 0] && !(s[6] == 0 && s[7] <= 1) {
        return Some(v4(s[6], s[7]));
    }
    if s[0] == 0x0064 && s[1] == 0xff9b && s[2..6] == [0, 0, 0, 0] {
        return Some(v4(s[6], s[7]));
    }
    if s[0] == 0x2002 {
        return Some(v4(s[1], s[2]));
    }
    None
}

fn ensure_within_root(root: &Path, path: &Path) -> Result<()> {
    if !path.starts_with(root) {
        bail!("requested path is outside VESPER_INGEST_ROOT");
    }
    Ok(())
}

fn collect_supported_files(directory: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries = fs::read_dir(directory)
        .context("failed to read source directory")?
        .collect::<std::io::Result<Vec<_>>>()
        .context("failed to list source directory")?;
    entries.sort_by_key(|entry| entry.file_name());

    for entry in entries {
        let file_type = entry
            .file_type()
            .context("failed to inspect directory entry")?;
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            collect_supported_files(&path, files)?;
        } else if file_type.is_file() && is_supported_file(&path) {
            files.push(path);
            if files.len() > MAX_DIRECTORY_FILES {
                bail!("a single import is limited to 50 files");
            }
        }
    }
    Ok(())
}

fn is_supported_file(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("txt" | "md" | "markdown" | "html" | "htm")
    )
}

fn is_html_file(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("html" | "htm")
    )
}

/// HTML → 结构化 Markdown 风格文本：
/// - 跳过 head/script/style/nav/footer/header/aside/form/button/svg 等噪音；
/// - 保留 h1-h6 标题（`#` 前缀）、列表（`- `）、blockquote、分隔线与 `<pre>` 代码围栏；
/// - 块级标签换行分段，内联空白折叠，实体解码。
fn html_to_text(html: &str) -> String {
    const SKIP_TAGS: &[&str] = &[
        "head", "script", "style", "noscript", "svg", "template", "nav", "footer", "header",
        "aside", "form", "iframe", "button", "select",
    ];
    const BLOCK_TAGS: &[&str] = &[
        "p", "div", "section", "article", "main", "ul", "ol", "table", "tr", "dl", "dt", "dd",
        "figure", "figcaption",
    ];

    let mut out = String::with_capacity(html.len());
    let mut pos = 0usize;
    let mut skip_tag: Option<(String, usize)> = None;
    let mut pre_depth = 0usize;

    while pos < html.len() {
        let Some(rel) = html[pos..].find('<') else {
            let tail = &html[pos..];
            if skip_tag.is_none() {
                push_html_text(&mut out, tail, pre_depth > 0);
            }
            break;
        };
        let text = &html[pos..pos + rel];
        if skip_tag.is_none() && !text.is_empty() {
            push_html_text(&mut out, text, pre_depth > 0);
        }
        pos += rel + 1;

        if html[pos..].starts_with("!--") {
            match html[pos..].find("-->") {
                Some(end) => {
                    pos += end + 3;
                    continue;
                }
                None => break,
            }
        }
        if html[pos..].starts_with('!') || html[pos..].starts_with('?') {
            match html[pos..].find('>') {
                Some(end) => {
                    pos += end + 1;
                    continue;
                }
                None => break,
            }
        }
        let Some(end_rel) = html[pos..].find('>') else {
            break;
        };
        let raw_tag = html[pos..pos + end_rel].trim();
        pos += end_rel + 1;

        let closing = raw_tag.starts_with('/');
        let self_closing = raw_tag.trim_end().ends_with('/');
        let name_part = if closing { &raw_tag[1..] } else { raw_tag };
        let name = name_part
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.is_empty() {
            continue;
        }
        let void = matches!(
            name.as_str(),
            "br" | "hr" | "img" | "meta" | "link" | "input" | "source" | "area" | "base"
                | "col" | "embed" | "param" | "track" | "wbr"
        );

        if let Some((skip_name, depth)) = skip_tag.as_mut() {
            if name == *skip_name && !void && !self_closing {
                if closing {
                    *depth -= 1;
                    if *depth == 0 {
                        skip_tag = None;
                    }
                } else {
                    *depth += 1;
                }
            }
            continue;
        }

        if !closing && !self_closing && SKIP_TAGS.contains(&name.as_str()) {
            skip_tag = Some((name, 1));
            continue;
        }

        match name.as_str() {
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                if closing {
                    out.push('\n');
                } else {
                    let level = name[1..].parse::<usize>().unwrap_or(1);
                    out.push_str("\n\n");
                    out.push_str(&"#".repeat(level));
                    out.push(' ');
                }
            }
            "br" => out.push('\n'),
            "hr" => out.push_str("\n\n---\n\n"),
            "li" => {
                if closing {
                    out.push('\n');
                } else {
                    out.push_str("\n- ");
                }
            }
            "td" | "th" => out.push_str(" | "),
            "blockquote" => {
                if closing {
                    out.push('\n');
                } else {
                    out.push_str("\n\n> ");
                }
            }
            "pre" => {
                if closing {
                    pre_depth = pre_depth.saturating_sub(1);
                    out.push_str("\n```\n");
                } else {
                    pre_depth += 1;
                    out.push_str("\n\n```\n");
                }
            }
            _ if BLOCK_TAGS.contains(&name.as_str()) => out.push('\n'),
            _ => {}
        }
    }
    normalize_html_text(&out)
}

fn push_html_text(out: &mut String, text: &str, preserve: bool) {
    if text.is_empty() {
        return;
    }
    if preserve {
        out.push_str(text);
        return;
    }
    let parts = text.split_whitespace().collect::<Vec<_>>();
    if parts.is_empty() {
        if !out.is_empty() && !out.ends_with(char::is_whitespace) {
            out.push(' ');
        }
        return;
    }
    if text.chars().next().map_or(false, char::is_whitespace)
        && !out.is_empty()
        && !out.ends_with(char::is_whitespace)
    {
        out.push(' ');
    }
    out.push_str(&parts.join(" "));
    if text.chars().last().map_or(false, char::is_whitespace) && !out.ends_with('\n') {
        out.push(' ');
    }
}

fn normalize_html_text(raw: &str) -> String {
    let decoded = decode_html_entities(raw);
    let normalized = decoded.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = Vec::new();
    let mut in_fence = false;
    for line in normalized.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            lines.push(trimmed.trim_end().to_owned());
            continue;
        }
        if in_fence {
            lines.push(line.trim_end().to_owned());
        } else {
            let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
            if collapsed.is_empty() {
                if !lines.last().map_or(true, |last| last.is_empty()) {
                    lines.push(String::new());
                }
            } else {
                lines.push(collapsed);
            }
        }
    }
    while lines.first().map_or(false, |line| line.is_empty()) {
        lines.remove(0);
    }
    while lines.last().map_or(false, |line| line.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

fn decode_html_entities(text: &str) -> String {
    let mut decoded = String::with_capacity(text.len());
    let mut remaining = text;
    while let Some(start) = remaining.find('&') {
        decoded.push_str(&remaining[..start]);
        remaining = &remaining[start..];
        let Some(end) = remaining.find(';').filter(|end| *end <= 12) else {
            decoded.push('&');
            remaining = &remaining[1..];
            continue;
        };
        let entity = &remaining[1..end];
        let character = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" => Some(' '),
            value if value.starts_with("#x") || value.starts_with("#X") => {
                u32::from_str_radix(&value[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
            }
            value if value.starts_with('#') => value[1..].parse().ok().and_then(char::from_u32),
            _ => None,
        };
        if let Some(character) = character {
            decoded.push(character);
        } else {
            decoded.push_str(&remaining[..=end]);
        }
        remaining = &remaining[end + 1..];
    }
    decoded.push_str(remaining);
    decoded
}

/// 提取 `<title>`（优先）或第一个 `<h1>` 作为文档标题。
fn extract_html_title(html: &str) -> Option<String> {
    for tag in ["title", "h1"] {
        if let Some((start, end)) = find_tag_content(html, tag) {
            let title = plain_fragment(&html[start..end]);
            if !title.is_empty() {
                return Some(truncate_chars(&title, 255));
            }
        }
    }
    None
}

fn find_tag_content(html: &str, tag: &str) -> Option<(usize, usize)> {
    let lower = html.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}");
    let mut search = 0usize;
    while let Some(rel) = lower[search..].find(&open) {
        let start = search + rel;
        let after = start + open.len();
        let boundary_ok = lower[after..]
            .chars()
            .next()
            .map_or(false, |c| c == '>' || c.is_whitespace());
        if boundary_ok {
            if let Some(gt) = lower[after..].find('>') {
                let content_start = after + gt + 1;
                if let Some(close_rel) = lower[content_start..].find(&close) {
                    return Some((content_start, content_start + close_rel));
                }
            }
        }
        search = start + open.len();
        if search >= lower.len() {
            break;
        }
    }
    None
}

fn plain_fragment(fragment: &str) -> String {
    let mut text = String::new();
    let mut remaining = fragment;
    while let Some(lt) = remaining.find('<') {
        text.push_str(&remaining[..lt]);
        match remaining[lt..].find('>') {
            Some(gt) => remaining = &remaining[lt + gt + 1..],
            None => {
                remaining = "";
                break;
            }
        }
    }
    text.push_str(remaining);
    decode_html_entities(&text)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_owned()
    } else {
        text.chars().take(max_chars).collect()
    }
}

/// 超长时保留末尾 `max_chars - 1` 个字符并在开头加 `…`（章节路径最具体的部分在末尾）。
fn truncate_chars_keep_end(text: &str, max_chars: usize) -> String {
    let total = char_len(text);
    if total <= max_chars {
        return text.to_owned();
    }
    if max_chars == 0 {
        return String::new();
    }
    let keep = max_chars - 1;
    let tail: String = text.chars().skip(total - keep).collect();
    format!("…{}", tail.trim_start())
}

/// 文档中的一个块：段落 / 列表 / 引用，或完整的围栏代码块。
struct Block {
    text: String,
    code: bool,
}

/// 按 Markdown 标题 / 段落 / 代码块把文档切成带章节路径的知识块：
/// - 章节路径截断到 `MAX_HEADING_CHARS` 个字符；
/// - 相邻的打包知识块之间带 `CHUNK_OVERLAP` 个字符左右的重叠（尽量从句子边界开始，不跨代码围栏）；
/// - 超长代码块按行切分，每一片都重新补上开/闭围栏；
/// - 没有闭合的围栏按普通文本处理，不会吞掉后面的标题；
/// - 只有标题没有正文的文档也会生成一个由标题组成的知识块。
pub fn split_into_chunks(text: &str) -> Vec<KnowledgeChunk> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized.lines().map(str::trim_end).collect();
    let literal_fences = unmatched_fence_openers(&lines);

    let mut sections: Vec<(String, Vec<Block>)> = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut heading_lines: Vec<String> = Vec::new();
    let mut current_heading = String::new();
    let mut blocks: Vec<Block> = Vec::new();
    let mut paragraph: Vec<String> = Vec::new();
    let mut code_lines: Option<Vec<String>> = None;
    let mut fence_marker = String::new();

    for (index, line) in lines.iter().copied().enumerate() {
        if let Some(code) = code_lines.as_mut() {
            code.push(line.to_owned());
            if is_fence_close(line.trim(), &fence_marker) {
                if let Some(code) = code_lines.take() {
                    blocks.push(Block {
                        text: code.join("\n"),
                        code: true,
                    });
                }
                fence_marker.clear();
            }
            continue;
        }
        let trimmed = line.trim();
        if !literal_fences.contains(&index) {
            if let Some(marker) = fence_opener(trimmed) {
                flush_paragraph(&mut paragraph, &mut blocks);
                fence_marker = marker;
                code_lines = Some(vec![line.to_owned()]);
                continue;
            }
        }
        if let Some((level, title)) = parse_markdown_heading(trimmed) {
            flush_paragraph(&mut paragraph, &mut blocks);
            flush_section(&mut sections, &current_heading, &mut blocks);
            heading_lines.push(trimmed.to_owned());
            while heading_stack
                .last()
                .map_or(false, |(stack_level, _)| *stack_level >= level)
            {
                heading_stack.pop();
            }
            heading_stack.push((level, title));
            let path = heading_stack
                .iter()
                .map(|(_, title)| title.as_str())
                .collect::<Vec<_>>()
                .join(" › ");
            current_heading = truncate_chars(&path, MAX_HEADING_CHARS);
            continue;
        }
        if trimmed.is_empty() {
            flush_paragraph(&mut paragraph, &mut blocks);
            continue;
        }
        paragraph.push(line.to_owned());
    }
    // `unmatched_fence_openers` 已经保证这里不会有未闭合的围栏；保险起见补上闭合围栏。
    if let Some(mut code) = code_lines {
        code.push(fence_marker.clone());
        blocks.push(Block {
            text: code.join("\n"),
            code: true,
        });
    }
    flush_paragraph(&mut paragraph, &mut blocks);
    flush_section(&mut sections, &current_heading, &mut blocks);

    let mut chunks = Vec::new();
    for (heading, blocks) in sections {
        let heading = Some(heading).filter(|heading| !heading.trim().is_empty());
        let mut current = String::new();
        let mut current_len = 0usize;
        for block in blocks {
            let text = block.text.trim();
            if text.is_empty() {
                continue;
            }
            let block_len = char_len(text);
            if block_len > CHUNK_SIZE {
                if !current.trim().is_empty() {
                    chunks.push(KnowledgeChunk {
                        heading: heading.clone(),
                        content: std::mem::take(&mut current),
                    });
                }
                current.clear();
                current_len = 0;
                let pieces = if block.code {
                    split_code_block(text)
                } else {
                    split_long_text(text)
                };
                for piece in pieces {
                    if piece.trim().is_empty() {
                        continue;
                    }
                    chunks.push(KnowledgeChunk {
                        heading: heading.clone(),
                        content: piece,
                    });
                }
                continue;
            }
            if current_len > 0 && current_len + 2 + block_len > CHUNK_SIZE {
                let finished = std::mem::take(&mut current);
                current_len = 0;
                let overlap = overlap_tail(&finished);
                chunks.push(KnowledgeChunk {
                    heading: heading.clone(),
                    content: finished,
                });
                if let Some(overlap) = overlap {
                    let overlap_len = char_len(&overlap);
                    if overlap_len + 2 + block_len <= CHUNK_SIZE {
                        current = overlap;
                        current_len = overlap_len;
                    }
                }
            }
            if !current.is_empty() {
                current.push_str("\n\n");
                current_len += 2;
            }
            current.push_str(text);
            current_len += block_len;
        }
        if !current.trim().is_empty() {
            chunks.push(KnowledgeChunk {
                heading: heading.clone(),
                content: current,
            });
        }
    }

    if chunks.is_empty() && !heading_lines.is_empty() {
        for piece in split_long_text(&heading_lines.join("\n")) {
            if !piece.trim().is_empty() {
                chunks.push(KnowledgeChunk {
                    heading: None,
                    content: piece,
                });
            }
        }
    }
    chunks
}

/// 开围栏：至少 3 个连续的 ``` ` ``` 或 `~`，返回围栏标记本身（如 "````"）。
fn fence_opener(trimmed: &str) -> Option<String> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|c| *c == first).count();
    (count >= 3).then(|| first.to_string().repeat(count))
}

/// 闭围栏：与开围栏同字符、长度不短于开围栏，后面只能是空白。
fn is_fence_close(trimmed: &str, marker: &str) -> bool {
    let Some(fence_char) = marker.chars().next() else {
        return false;
    };
    let count = trimmed.chars().take_while(|c| *c == fence_char).count();
    count >= char_len(marker) && trimmed.chars().skip(count).all(char::is_whitespace)
}

/// 找出到文末都没有闭合的开围栏行，把它们当作普通文本（否则后面的标题都会被吞进代码块）。
/// 去掉一个未闭合的开围栏后，后面的行可能形成新的配对，所以循环到稳定为止。
fn unmatched_fence_openers(lines: &[&str]) -> HashSet<usize> {
    let mut literal = HashSet::new();
    loop {
        let mut open: Option<(usize, String)> = None;
        for (index, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            let closes = matches!(&open, Some((_, marker)) if is_fence_close(trimmed, marker));
            if closes {
                open = None;
                continue;
            }
            if open.is_none() && !literal.contains(&index) {
                if let Some(marker) = fence_opener(trimmed) {
                    open = Some((index, marker));
                }
            }
        }
        match open {
            Some((index, _)) => {
                literal.insert(index);
            }
            None => return literal,
        }
    }
}

/// 上一个知识块末尾约 `CHUNK_OVERLAP` 个字符，作为下一个知识块的开头：
/// - 尽量从句子 / 行边界之后开始；
/// - 末尾含代码围栏时只取最后一个围栏之后的文字，避免产生不成对的围栏。
fn overlap_tail(text: &str) -> Option<String> {
    let total = char_len(text);
    if CHUNK_OVERLAP == 0 || total <= CHUNK_OVERLAP {
        return None;
    }
    let start = text.char_indices().nth(total - CHUNK_OVERLAP)?.0;
    let tail = &text[start..];
    let last_fence = tail.rfind("```").max(tail.rfind("~~~"));
    let candidate = match last_fence {
        // 围栏标记是 ASCII，`fence + 3` 一定落在字符边界上。
        Some(fence) => &tail[fence + 3..],
        None => {
            let boundary = tail
                .char_indices()
                .find(|(_, c)| {
                    matches!(c, '。' | '！' | '？' | '；' | '!' | '?' | ';' | '.' | '\n')
                })
                .map(|(index, c)| index + c.len_utf8());
            match boundary {
                Some(boundary) if !tail[boundary..].trim().is_empty() => &tail[boundary..],
                _ => tail,
            }
        }
    };
    let candidate = candidate.trim();
    (!candidate.is_empty()).then(|| candidate.to_owned())
}

/// 超长围栏代码块按行切分，每片都带上原来的开围栏（含语言标注）和闭围栏。
fn split_code_block(block: &str) -> Vec<String> {
    let lines: Vec<&str> = block.lines().collect();
    let opener = lines.first().copied().unwrap_or("").trim();
    let Some(marker) = fence_opener(opener) else {
        return split_long_text(block);
    };
    let closed = lines.len() > 1 && is_fence_close(lines[lines.len() - 1].trim(), &marker);
    let body_end = if closed { lines.len() - 1 } else { lines.len() };
    let body = &lines[1..body_end.max(1)];
    let overhead = char_len(opener) + char_len(&marker) + 2;
    let budget = CHUNK_SIZE.saturating_sub(overhead).max(CHUNK_SIZE / 2);

    let wrap = |body_lines: &[String]| format!("{opener}\n{}\n{marker}", body_lines.join("\n"));
    let mut pieces = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut current_len = 0usize;
    for line in body {
        let segments: Vec<String> = if char_len(line) > budget {
            line.chars()
                .collect::<Vec<_>>()
                .chunks(budget)
                .map(|segment| segment.iter().collect())
                .collect()
        } else {
            vec![(*line).to_owned()]
        };
        for segment in segments {
            let segment_len = char_len(&segment);
            if !current.is_empty() && current_len + 1 + segment_len > budget {
                pieces.push(wrap(&current));
                current.clear();
                current_len = 0;
            }
            current_len += if current.is_empty() {
                segment_len
            } else {
                segment_len + 1
            };
            current.push(segment);
        }
    }
    if !current.is_empty() {
        pieces.push(wrap(&current));
    }
    pieces
}

fn flush_paragraph(paragraph: &mut Vec<String>, blocks: &mut Vec<Block>) {
    if paragraph.is_empty() {
        return;
    }
    let text = paragraph.join("\n");
    let trimmed = text.trim();
    if !trimmed.is_empty() {
        blocks.push(Block {
            text: trimmed.to_owned(),
            code: false,
        });
    }
    paragraph.clear();
}

fn flush_section(sections: &mut Vec<(String, Vec<Block>)>, heading: &str, blocks: &mut Vec<Block>) {
    if blocks.is_empty() {
        return;
    }
    sections.push((heading.to_owned(), std::mem::take(blocks)));
}

fn parse_markdown_heading(line: &str) -> Option<(usize, String)> {
    let trimmed = line.trim_start();
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.is_empty() && !rest.chars().next().map_or(false, char::is_whitespace) {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() {
        None
    } else {
        Some((hashes, title.to_owned()))
    }
}

fn split_long_text(text: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_len = 0usize;
    for unit in split_sentence_units(text) {
        let unit = unit.trim();
        if unit.is_empty() {
            continue;
        }
        let unit_len = char_len(unit);
        if unit_len > CHUNK_SIZE {
            if !current.trim().is_empty() {
                chunks.push(std::mem::take(&mut current));
                current_len = 0;
            }
            let chars: Vec<char> = unit.chars().collect();
            let mut start = 0usize;
            while start < chars.len() {
                let end = (start + CHUNK_SIZE).min(chars.len());
                let piece = chars[start..end].iter().collect::<String>();
                let piece = piece.trim().to_owned();
                if !piece.is_empty() {
                    chunks.push(piece);
                }
                if end == chars.len() {
                    break;
                }
                start = end - CHUNK_OVERLAP;
            }
            continue;
        }
        if current_len > 0 && current_len + 1 + unit_len > CHUNK_SIZE {
            chunks.push(std::mem::take(&mut current));
            current_len = 0;
        }
        if !current.is_empty() {
            current.push('\n');
            current_len += 1;
        }
        current.push_str(unit);
        current_len += unit_len;
    }
    if !current.trim().is_empty() {
        chunks.push(current);
    }
    chunks
}

fn split_sentence_units(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut units = Vec::new();
    let mut current = String::new();
    for (index, ch) in chars.iter().enumerate() {
        current.push(*ch);
        let break_here = matches!(ch, '。' | '！' | '？' | '；' | '!' | '?' | ';' | '\n')
            || (*ch == '.' && chars.get(index + 1).map_or(true, |next| next.is_whitespace()));
        if break_here {
            units.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        units.push(current);
    }
    units
}

fn char_len(text: &str) -> usize {
    text.chars().count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashSet, env, net::Ipv6Addr, time::SystemTime};

    #[test]
    fn chunks_are_overlapped_and_unicode_safe() {
        let text = "知".repeat(CHUNK_SIZE + 1);
        let chunks = split_into_chunks(&text);

        assert_eq!(chunks.len(), 2);
        assert_eq!(char_len(&chunks[0].content), CHUNK_SIZE);
        assert_eq!(char_len(&chunks[1].content), CHUNK_OVERLAP + 1);
        assert!(chunks[0].heading.is_none());
        let tail: String = chunks[0]
            .content
            .chars()
            .rev()
            .take(CHUNK_OVERLAP)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        assert!(chunks[1].content.starts_with(&tail));
    }

    #[test]
    fn empty_documents_have_no_chunks() {
        assert!(split_into_chunks(" \n\t ").is_empty());
    }

    #[test]
    fn markdown_chunks_follow_headings_and_preserve_code_blocks() {
        let text = "# 安装\n\n先下载源码。\n\n## Linux\n\n```bash\napt install vesper\n```\n\n然后运行。\n\n# 使用\n\n启动服务即可。";
        let chunks = split_into_chunks(text);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].heading.as_deref(), Some("安装"));
        assert_eq!(chunks[0].content, "先下载源码。");
        assert_eq!(chunks[1].heading.as_deref(), Some("安装 › Linux"));
        assert!(chunks[1].content.contains("```bash\napt install vesper\n```"));
        assert!(chunks[1].content.contains("然后运行。"));
        assert_eq!(chunks[2].heading.as_deref(), Some("使用"));
        assert_eq!(chunks[2].content, "启动服务即可。");
    }

    #[test]
    fn long_sections_are_packed_within_limit_and_keep_heading() {
        let paragraph = "这是一个比较长的段落，用来测试知识块不会超过大小限制。".repeat(16);
        let text = format!("## 说明\n\n{paragraph}\n\n{paragraph}");
        let chunks = split_into_chunks(&text);
        assert!(chunks.len() >= 2);
        for chunk in &chunks {
            assert!(char_len(&chunk.content) <= CHUNK_SIZE);
            assert_eq!(chunk.heading.as_deref(), Some("说明"));
        }
        // 内容不能丢，标题本身不应该混进正文
        let combined: String = chunks.iter().map(|chunk| chunk.content.as_str()).collect();
        assert!(!combined.contains("## 说明"));
        assert!(combined.matches("这是一个比较长的段落").count() >= 32);
    }

    #[test]
    fn short_headings_without_body_are_skipped() {
        let chunks = split_into_chunks("# 空章节\n\n# 有内容\n\n正文。");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].heading.as_deref(), Some("有内容"));
        assert_eq!(chunks[0].content, "正文。");
    }

    #[test]
    fn local_imports_read_supported_files_and_strip_html() {
        let unique = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = env::temp_dir().join(format!("vesper-ingest-{}-{unique}", std::process::id()));
        let docs = root.join("docs");
        fs::create_dir_all(&docs).unwrap();
        fs::write(docs.join("notes.md"), "# 笔记标题\n\n  knowledge text  ").unwrap();
        fs::write(
            docs.join("page.html"),
            "<html><head><title>页面标题</title><script>secret()</script></head><body><nav>导航</nav><p>A &amp; B</p></body></html>",
        )
        .unwrap();

        let sources = read_local_sources(&root, "docs").unwrap();
        assert_eq!(sources.len(), 2);
        let notes = sources.iter().find(|source| source.title == "笔记标题").unwrap();
        assert!(notes.content.contains("knowledge text"));
        let page = sources.iter().find(|source| source.title == "页面标题").unwrap();
        assert!(page.content.contains("A & B"));
        assert!(!page.content.contains("secret"));
        assert!(!page.content.contains("导航"));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn html_to_text_preserves_structure_and_skips_boilerplate() {
        let html = r#"<!doctype html><html><head><title>示例 &amp; 文档</title><style>.x{}</style></head>
        <body>
          <header>站点页眉</header>
          <nav><a href="/">首页</a><a href="/docs">文档</a></nav>
          <main>
            <h1>Vesper 指南</h1>
            <p>第一段 <strong>加粗</strong> 内容。</p>
            <h2>安装步骤</h2>
            <ul><li>下载代码</li><li>运行 <code>cargo run</code></li></ul>
            <pre>fn main() {
    println!("hi");
}</pre>
            <blockquote>提示：先配置 MySQL。</blockquote>
            <footer>页脚版权</footer>
          </main>
          <aside>侧边栏广告</aside>
          <script>alert("x")</script>
          <form><input value="x"></form>
        </body></html>"#;
        let title = extract_html_title(html).unwrap();
        assert_eq!(title, "示例 & 文档");
        let text = html_to_text(html);
        assert!(text.contains("# Vesper 指南"));
        assert!(text.contains("## 安装步骤"));
        assert!(text.contains("- 下载代码"));
        assert!(text.contains("- 运行 cargo run"));
        assert!(text.contains("```\nfn main() {\n    println!(\"hi\");\n}\n```"));
        assert!(text.contains("> 提示：先配置 MySQL。"));
        assert!(text.contains("第一段 加粗 内容。"));
        for noise in ["站点页眉", "首页", "文档", "页脚版权", "侧边栏广告", "alert"] {
            assert!(!text.contains(noise), "should strip boilerplate: {noise}");
        }
        // 切块后能带上章节路径
        let chunks = split_into_chunks(&text);
        let headings: HashSet<_> = chunks
            .iter()
            .filter_map(|chunk| chunk.heading.as_deref())
            .collect();
        assert!(headings.contains("Vesper 指南"));
        assert!(headings.contains("Vesper 指南 › 安装步骤"));
    }

    #[test]
    fn html_title_falls_back_to_h1() {
        let html = "<html><body><h1>只有一级标题</h1><p>正文</p></body></html>";
        assert_eq!(extract_html_title(html).as_deref(), Some("只有一级标题"));
        assert!(extract_html_title("<html><body><p>无标题</p></body></html>").is_none());
    }

    #[test]
    fn http_body_charset_is_respected() {
        // "你好" 的 GBK 编码
        let gbk = [0xC4u8, 0xE3, 0xBA, 0xC3];
        let decoded = decode_http_body(&gbk, "text/html; charset=gbk", true);
        assert_eq!(decoded, "你好");

        let html = b"<html><head><meta charset=\"gb2312\"></head><body>...</body></html>";
        assert_eq!(detect_meta_charset(html).as_deref(), Some("gb2312"));

        // HTML 没有响应头 charset 时，根据 <meta charset> 解码
        let mut body = html.to_vec();
        body.extend_from_slice(&gbk);
        assert!(decode_http_body(&body, "text/html", true).ends_with("你好"));

        // 没有声明 charset 时默认按 UTF-8 解码
        assert_eq!(decode_http_body("中文".as_bytes(), "text/plain", false), "中文");
    }

    #[test]
    fn url_title_uses_last_path_segment_or_host() {
        let url = Url::parse("https://example.com/docs/rust-guide.html").unwrap();
        assert_eq!(title_from_url(&url), "rust-guide");
        let root = Url::parse("https://example.com/").unwrap();
        assert_eq!(title_from_url(&root), "example.com");
    }

    #[test]
    fn local_import_rejects_paths_outside_root() {
        let unique = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let parent = env::temp_dir().join(format!("vesper-ingest-{}-{unique}", std::process::id()));
        let root = parent.join("root");
        fs::create_dir_all(&root).unwrap();
        let outside = parent.join("outside.md");
        fs::write(&outside, "outside").unwrap();

        assert!(read_local_sources(&root, "../outside.md").is_err());

        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn url_import_blocks_private_ip_addresses() {
        assert!(!is_public_ip(IpAddr::V4(Ipv4Addr::LOCALHOST)));
        assert!(!is_public_ip(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 1))));
        assert!(is_public_ip(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))));
        assert!(!is_public_ip(IpAddr::V6(Ipv6Addr::LOCALHOST)));
    }

    fn v6(text: &str) -> IpAddr {
        IpAddr::V6(text.parse::<Ipv6Addr>().unwrap())
    }

    #[test]
    fn url_import_checks_ipv4_embedded_in_ipv6() {
        // IPv4-mapped / IPv4-compatible / IPv4-translated
        assert!(!is_public_ip(v6("::ffff:127.0.0.1")));
        assert!(!is_public_ip(v6("::ffff:10.1.2.3")));
        assert!(is_public_ip(v6("::ffff:8.8.8.8")));
        assert!(!is_public_ip(v6("::127.0.0.1")));
        assert!(!is_public_ip(v6("::ffff:0:192.168.0.1")));
        // 6to4：2002:c0a8:0101:: 内嵌 192.168.1.1
        assert!(!is_public_ip(v6("2002:c0a8:101::1")));
        assert!(is_public_ip(v6("2002:808:808::1")));
        // NAT64 well-known prefix
        assert!(!is_public_ip(v6("64:ff9b::10.0.0.1")));
        assert!(is_public_ip(v6("64:ff9b::8.8.8.8")));
        assert!(!is_public_ip(v6("64:ff9b:1::8.8.8.8")));
        // Teredo、站点本地、未指定、回环
        assert!(!is_public_ip(v6("2001:0:4136:e378:8000:63bf:3fff:fdd2")));
        assert!(!is_public_ip(v6("fec0::1")));
        assert!(!is_public_ip(v6("::")));
        assert!(!is_public_ip(v6("::1")));
        assert!(is_public_ip(v6("2606:4700:4700::1111")));
    }

    #[test]
    fn packed_chunks_overlap_from_a_sentence_boundary() {
        let first = "第一段的句子。".repeat(70);
        let second = "第二段的句子。".repeat(70);
        let chunks = split_into_chunks(&format!("{first}\n\n{second}"));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].content, first);
        let (overlap, rest) = chunks[1].content.split_once("\n\n").unwrap();
        assert_eq!(rest, second);
        assert!(!overlap.is_empty() && char_len(overlap) <= CHUNK_OVERLAP);
        assert!(overlap.starts_with("第一段的句子。"));
        assert!(chunks[0].content.ends_with(overlap));
        for chunk in &chunks {
            assert!(char_len(&chunk.content) <= CHUNK_SIZE);
        }
    }

    #[test]
    fn overlap_never_starts_inside_a_code_fence() {
        let code = format!("```\n{}\n```", "x = 1\n".repeat(30).trim_end());
        let tail = overlap_tail(&code);
        assert!(tail.is_none(), "unexpected overlap: {tail:?}");
        let mixed = format!("{code}\n\n后面的说明文字。");
        assert_eq!(overlap_tail(&mixed).as_deref(), Some("后面的说明文字。"));
    }

    #[test]
    fn long_code_blocks_are_split_with_fences_reopened() {
        let body = (0..60)
            .map(|i| format!("let value_{i} = {i}; // padding padding padding"))
            .collect::<Vec<_>>()
            .join("\n");
        let text = format!("## 代码\n\n```rust\n{body}\n```");
        let chunks = split_into_chunks(&text);
        assert!(chunks.len() >= 3);
        let mut seen = 0;
        for chunk in &chunks {
            assert_eq!(chunk.heading.as_deref(), Some("代码"));
            assert!(char_len(&chunk.content) <= CHUNK_SIZE);
            assert!(chunk.content.starts_with("```rust\n"), "{}", chunk.content);
            assert!(chunk.content.ends_with("\n```"), "{}", chunk.content);
            seen += chunk.content.matches("let value_").count();
        }
        assert_eq!(seen, 60);
    }

    #[test]
    fn longer_fences_contain_shorter_ones() {
        assert!(is_fence_close("```", "```"));
        assert!(is_fence_close("````", "```"));
        assert!(!is_fence_close("```rust", "```"));
        assert!(!is_fence_close("``", "```"));
        let chunks = split_into_chunks("````md\n```\ninner\n```\n````\n\nafter");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, "````md\n```\ninner\n```\n````\n\nafter");
    }

    #[test]
    fn unclosed_fence_does_not_swallow_later_headings() {
        let chunks = split_into_chunks("# A\n\n```\nstray\n\n# B\n\n正文B");
        let a = chunks
            .iter()
            .find(|chunk| chunk.heading.as_deref() == Some("A"))
            .unwrap();
        assert!(a.content.contains("stray"));
        let b = chunks
            .iter()
            .find(|chunk| chunk.heading.as_deref() == Some("B"))
            .unwrap();
        assert_eq!(b.content, "正文B");
    }

    #[test]
    fn heading_only_documents_keep_their_headings() {
        let chunks = split_into_chunks("# 标题一\n\n## 标题二");
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].heading.is_none());
        assert_eq!(chunks[0].content, "# 标题一\n## 标题二");
    }

    #[test]
    fn long_heading_paths_are_truncated() {
        let text = format!("# {}\n\n正文。", "长".repeat(600));
        let chunks = split_into_chunks(&text);
        let heading = chunks[0].heading.as_deref().unwrap();
        assert_eq!(char_len(heading), MAX_HEADING_CHARS);

        let stored = stored_chunk_content(Some(heading), "正文。");
        let first_line = stored.lines().next().unwrap();
        assert_eq!(char_len(first_line), MAX_HEADING_PREFIX_CHARS + 2);
        assert!(first_line.starts_with("[…"));
        assert_eq!(
            stored_chunk_content(Some("安装 › Linux"), "正文"),
            "[安装 › Linux]\n正文"
        );
    }

    #[test]
    fn search_queries_are_sanitized_and_capped() {
        assert_eq!(sanitize_search_query("  hello\n\tworld\u{0}  "), "hello world");
        assert_eq!(
            char_len(&sanitize_search_query(&"字".repeat(300))),
            MAX_SEARCH_QUERY_CHARS
        );
        assert!(sanitize_search_query(" \u{7} ").is_empty());
    }

    #[test]
    fn sources_are_trimmed_before_hashing() {
        assert_eq!(normalize_source(Some("  docs/a.md \n")), Some("docs/a.md"));
        assert_eq!(normalize_source(Some("   ")), None);
        assert_eq!(normalize_source(None), None);
        // 与 MySQL `SHA2(..., 256)` 一致：小写十六进制。
        assert_eq!(
            sha256_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn title_scores_boost_and_reorder_hits() {
        let hit = |document_id: u64, chunk_index: u32, score: f64| KnowledgeHit {
            document_id,
            title: String::new(),
            source: None,
            chunk_index,
            heading: None,
            content: String::new(),
            score,
        };
        let mut hits = vec![hit(1, 0, 1.0), hit(2, 3, 0.8), hit(2, 1, 0.8)];
        apply_title_scores(&mut hits, &[(2, 1.0)]);
        sort_hits(&mut hits);
        let order: Vec<(u64, u32)> = hits
            .iter()
            .map(|hit| (hit.document_id, hit.chunk_index))
            .collect();
        assert_eq!(order, vec![(2, 1), (2, 3), (1, 0)]);
        assert!((hits[0].score - 1.3).abs() < 1e-9);
    }

    fn normalize_sql(sql: &str) -> String {
        sql.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn schema_file_matches_code() {
        let schema = normalize_sql(include_str!("../knowledge_base.sql"));
        for ddl in [CREATE_DOCUMENTS_TABLE, CREATE_CHUNKS_TABLE] {
            let ddl = normalize_sql(ddl);
            assert!(
                schema.contains(&ddl),
                "knowledge_base.sql is out of sync with the code:\n{ddl}"
            );
        }
        // 迁移补的列在新库建表语句里也必须存在。
        for &(table, column, _) in COLUMN_MIGRATIONS {
            let ddl = if table == DOCUMENTS_TABLE {
                CREATE_DOCUMENTS_TABLE
            } else {
                CREATE_CHUNKS_TABLE
            };
            assert!(
                ddl.contains(&format!("\n    {column} ")),
                "{table}.{column} missing from CREATE TABLE"
            );
        }
    }
}

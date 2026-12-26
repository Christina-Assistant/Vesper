use std::{
    fs,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{bail, Context, Result};
use reqwest::{redirect::Policy, Url};
use serde::Serialize;
use sha2::{Digest, Sha256};
use sqlx::{mysql::MySqlPoolOptions, MySql, MySqlPool, Row, Transaction};

const CHUNK_SIZE: usize = 800;
const CHUNK_OVERLAP: usize = 100;
const MAX_SOURCE_BYTES: usize = 1_000_000;
const MAX_DIRECTORY_FILES: usize = 50;
const MAX_REDIRECTS: usize = 5;

pub(crate) struct KnowledgeSource {
    pub title: String,
    pub source: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone)]
pub(crate) struct KnowledgeChunk {
    /// 章节路径（如 "安装 › Linux"），用于检索展示和给知识块增加上下文。
    pub heading: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone)]
pub(crate) struct StoredDocument {
    pub id: u64,
    pub chunks: usize,
    /// source 相同的文档再次导入时是覆盖更新，而不是新增。
    pub updated: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct KnowledgeDocumentSummary {
    pub id: u64,
    pub title: String,
    pub source: Option<String>,
    pub chunks: u64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Serialize)]
pub(crate) struct KnowledgeChunkView {
    pub chunk_index: u32,
    pub heading: Option<String>,
    pub content: String,
}

#[derive(Clone)]
pub(crate) struct KnowledgeStore {
    pool: MySqlPool,
}

#[derive(Debug, Serialize)]
pub(crate) struct KnowledgeHit {
    pub document_id: u64,
    pub title: String,
    pub source: Option<String>,
    pub chunk_index: u32,
    pub heading: Option<String>,
    pub content: String,
    pub score: f64,
}

impl KnowledgeStore {
    pub(crate) async fn connect(database_url: &str) -> Result<Self> {
        let pool = MySqlPoolOptions::new()
            .max_connections(5)
            .connect(database_url)
            .await
            .context("Failed to connect to MySQL knowledge database")?;
        let store = Self { pool };
        store.initialize().await?;
        Ok(store)
    }

    async fn initialize(&self) -> Result<()> {
        sqlx::query(
            "CREATE TABLE IF NOT EXISTS vesper_knowledge_documents (
                id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                title VARCHAR(255) NOT NULL,
                source VARCHAR(1024) NULL,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4",
        )
        .execute(&self.pool)
        .await
        .context("Failed to initialize knowledge documents table")?;

        sqlx::query(
            "CREATE TABLE IF NOT EXISTS vesper_knowledge_chunks (
                id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
                document_id BIGINT UNSIGNED NOT NULL,
                chunk_index INT UNSIGNED NOT NULL,
                content TEXT NOT NULL,
                UNIQUE KEY uq_vesper_knowledge_chunk (document_id, chunk_index),
                FULLTEXT KEY ft_vesper_knowledge_content (content) WITH PARSER ngram,
                CONSTRAINT fk_vesper_knowledge_document
                    FOREIGN KEY (document_id)
                    REFERENCES vesper_knowledge_documents (id)
                    ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4",
        )
        .execute(&self.pool)
        .await
        .context("Failed to initialize knowledge chunks table")?;

        // 兼容旧库：按需补列（幂等）。
        self.ensure_column(
            "vesper_knowledge_documents",
            "content_hash",
            "VARCHAR(64) NULL",
        )
        .await?;
        self.ensure_column(
            "vesper_knowledge_documents",
            "updated_at",
            "TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP",
        )
        .await?;
        self.ensure_column("vesper_knowledge_chunks", "heading", "VARCHAR(512) NULL")
            .await?;
        Ok(())
    }

    async fn ensure_column(&self, table: &str, column: &str, definition: &str) -> Result<()> {
        let exists = sqlx::query(
            "SELECT 1 AS found FROM information_schema.COLUMNS
             WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = ? AND COLUMN_NAME = ?",
        )
        .bind(table)
        .bind(column)
        .fetch_optional(&self.pool)
        .await
        .with_context(|| format!("Failed to inspect column {table}.{column}"))?;
        if exists.is_none() {
            let statement = format!("ALTER TABLE `{table}` ADD COLUMN {column} {definition}");
            sqlx::query(&statement)
                .execute(&self.pool)
                .await
                .with_context(|| format!("Failed to add column {table}.{column}"))?;
        }
        Ok(())
    }

    pub(crate) async fn add_document(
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
    /// - 同一 `source`（例如同一个 URL / 文件路径）再次导入时会覆盖旧内容与知识块；
    /// - 每个知识块带章节标题（`heading` 列 + 内容首行 `[章节路径]`），便于检索与展示；
    /// - 文档记录内容 SHA-256，方便前端排查是否内容有变化。
    pub(crate) async fn add_documents(
        &self,
        documents: &[KnowledgeSource],
    ) -> Result<Vec<StoredDocument>> {
        let mut transaction = self.pool.begin().await?;
        let mut stored = Vec::with_capacity(documents.len());
        for document in documents {
            let chunks = split_into_chunks(&document.content);
            let content_hash = sha256_hex(&document.content);
            let existing = match document
                .source
                .as_deref()
                .map(str::trim)
                .filter(|source| !source.is_empty())
            {
                Some(source) => sqlx::query(
                    "SELECT id FROM vesper_knowledge_documents WHERE source = ? ORDER BY id LIMIT 1",
                )
                .bind(source)
                .fetch_optional(&mut *transaction)
                .await?,
                None => None,
            };

            if let Some(row) = existing {
                let document_id: u64 = row.try_get("id")?;
                sqlx::query(
                    "UPDATE vesper_knowledge_documents
                     SET title = ?, content_hash = ?, updated_at = CURRENT_TIMESTAMP
                     WHERE id = ?",
                )
                .bind(&document.title)
                .bind(&content_hash)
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
                });
            } else {
                let result = sqlx::query(
                    "INSERT INTO vesper_knowledge_documents (title, source, content_hash)
                     VALUES (?, ?, ?)",
                )
                .bind(&document.title)
                .bind(document.source.as_deref())
                .bind(&content_hash)
                .execute(&mut *transaction)
                .await?;
                let document_id = result.last_insert_id();
                insert_chunks(&mut transaction, document_id, &chunks).await?;
                stored.push(StoredDocument {
                    id: document_id,
                    chunks: chunks.len(),
                    updated: false,
                });
            }
        }
        transaction.commit().await?;
        Ok(stored)
    }

    pub(crate) async fn delete_document(&self, document_id: u64) -> Result<bool> {
        let result = sqlx::query("DELETE FROM vesper_knowledge_documents WHERE id = ?")
            .bind(document_id)
            .execute(&self.pool)
            .await?;
        Ok(result.rows_affected() > 0)
    }

    pub(crate) async fn list_documents(&self) -> Result<Vec<KnowledgeDocumentSummary>> {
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

    pub(crate) async fn get_document(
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

    pub(crate) async fn search(&self, query: &str, limit: u8) -> Result<Vec<KnowledgeHit>> {
        let rows = sqlx::query(
            "SELECT d.id AS document_id, d.title, d.source, c.chunk_index, c.heading, c.content,
                    MATCH(c.content) AGAINST (? IN NATURAL LANGUAGE MODE) AS score
             FROM vesper_knowledge_chunks c
             JOIN vesper_knowledge_documents d ON d.id = c.document_id
             WHERE MATCH(c.content) AGAINST (? IN NATURAL LANGUAGE MODE)
             ORDER BY score DESC, c.chunk_index ASC
             LIMIT ?",
        )
        .bind(query)
        .bind(query)
        .bind(i64::from(limit))
        .fetch_all(&self.pool)
        .await
        .context("Failed to search the MySQL knowledge base")?;

        let mut hits = rows
            .into_iter()
            .map(map_hit)
            .collect::<Result<Vec<_>>>()?;

        // 单字查询 / ngram 没命中时，退回 LIKE 子串匹配（转义通配符）。
        if hits.is_empty() {
            let escaped = escape_like(query);
            let pattern = format!("%{escaped}%");
            let rows = sqlx::query(
                "SELECT d.id AS document_id, d.title, d.source, c.chunk_index, c.heading, c.content,
                        0.0 AS score
                 FROM vesper_knowledge_chunks c
                 JOIN vesper_knowledge_documents d ON d.id = c.document_id
                 WHERE c.content LIKE ? OR d.title LIKE ?
                 ORDER BY c.chunk_index ASC
                 LIMIT ?",
            )
            .bind(&pattern)
            .bind(&pattern)
            .bind(i64::from(limit))
            .fetch_all(&self.pool)
            .await
            .context("Failed to run fallback knowledge search")?;
            hits = rows.into_iter().map(map_hit).collect::<Result<Vec<_>>>()?;
        }
        Ok(hits)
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

fn escape_like(query: &str) -> String {
    query
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

async fn insert_chunks(
    transaction: &mut Transaction<'_, MySql>,
    document_id: u64,
    chunks: &[KnowledgeChunk],
) -> Result<()> {
    for (index, chunk) in chunks.iter().enumerate() {
        let heading = chunk
            .heading
            .as_deref()
            .map(str::trim)
            .filter(|heading| !heading.is_empty());
        let stored_content = match heading {
            // 章节路径写进知识块正文首行：FULLTEXT 检索和训练时都能带上上下文。
            Some(heading) => format!("[{heading}]\n{}", chunk.content),
            None => chunk.content.clone(),
        };
        sqlx::query(
            "INSERT INTO vesper_knowledge_chunks (document_id, chunk_index, heading, content)
             VALUES (?, ?, ?, ?)",
        )
        .bind(document_id)
        .bind(index as u32)
        .bind(heading)
        .bind(&stored_content)
        .execute(&mut **transaction)
        .await?;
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

pub(crate) fn read_local_sources(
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

pub(crate) async fn fetch_web_source(requested_url: &str) -> Result<KnowledgeSource> {
    let mut url = Url::parse(requested_url.trim()).context("invalid webpage URL")?;
    for redirect_count in 0..=MAX_REDIRECTS {
        let address = validate_public_url(&url).await?;
        let host = url.host_str().context("URL has no host")?.to_owned();
        // 总超时要覆盖「连接 + TLS + 读完整个响应体」：经本机加速器访问 GitHub 时
        // 吞吐可能只有 ~20KB/s，一个几百 KB 的仓库页下载就要几十秒，20 秒会误判超时。
        let client = reqwest::Client::builder()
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
    matches!(
        std::env::var("VESPER_INGEST_ALLOW_PRIVATE_URLS")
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
            let segments = address.segments();
            if segments[..5] == [0, 0, 0, 0, 0] && segments[5] == 0xffff {
                return is_public_ip(IpAddr::V4(Ipv4Addr::new(
                    (segments[6] >> 8) as u8,
                    segments[6] as u8,
                    (segments[7] >> 8) as u8,
                    segments[7] as u8,
                )));
            }
            !(address.is_loopback()
                || address.is_unspecified()
                || address.is_multicast()
                || (segments[0] & 0xfe00) == 0xfc00
                || (segments[0] & 0xffc0) == 0xfe80
                || (segments[0] == 0x2001 && segments[1] == 0x0db8)
                || (segments[0] == 0x0064 && segments[1] == 0xff9b))
        }
    }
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

/// 按 Markdown 标题 / 段落 / 代码块把文档切成带章节路径的知识块。
pub(crate) fn split_into_chunks(text: &str) -> Vec<KnowledgeChunk> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut sections: Vec<(String, Vec<String>)> = Vec::new();
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut current_heading = String::new();
    let mut blocks: Vec<String> = Vec::new();
    let mut paragraph: Vec<String> = Vec::new();
    let mut code_lines: Option<Vec<String>> = None;
    let mut fence_marker = String::new();

    for raw_line in normalized.lines() {
        let line = raw_line.trim_end();
        if let Some(lines) = code_lines.as_mut() {
            let trimmed_start = line.trim_start();
            if !fence_marker.is_empty() && trimmed_start.starts_with(&fence_marker) {
                lines.push(line.to_owned());
                blocks.push(code_lines.take().unwrap().join("\n"));
                fence_marker.clear();
            } else {
                lines.push(line.to_owned());
            }
            continue;
        }
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            flush_paragraph(&mut paragraph, &mut blocks);
            fence_marker = if trimmed.starts_with("```") {
                "```".to_owned()
            } else {
                "~~~".to_owned()
            };
            code_lines = Some(vec![line.to_owned()]);
            continue;
        }
        if let Some((level, title)) = parse_markdown_heading(trimmed) {
            flush_paragraph(&mut paragraph, &mut blocks);
            flush_section(&mut sections, &current_heading, &mut blocks);
            while heading_stack
                .last()
                .map_or(false, |(stack_level, _)| *stack_level >= level)
            {
                heading_stack.pop();
            }
            heading_stack.push((level, title));
            current_heading = heading_stack
                .iter()
                .map(|(_, title)| title.as_str())
                .collect::<Vec<_>>()
                .join(" › ");
            continue;
        }
        if trimmed.is_empty() {
            flush_paragraph(&mut paragraph, &mut blocks);
            continue;
        }
        paragraph.push(line.to_owned());
    }
    if let Some(lines) = code_lines {
        blocks.push(lines.join("\n"));
    }
    flush_paragraph(&mut paragraph, &mut blocks);
    flush_section(&mut sections, &current_heading, &mut blocks);

    let mut chunks = Vec::new();
    for (heading, blocks) in sections {
        let heading = Some(heading).filter(|heading| !heading.trim().is_empty());
        let mut current = String::new();
        let mut current_len = 0usize;
        for block in blocks {
            let block = block.trim();
            if block.is_empty() {
                continue;
            }
            let block_len = char_len(block);
            if block_len > CHUNK_SIZE {
                if !current.trim().is_empty() {
                    chunks.push(KnowledgeChunk {
                        heading: heading.clone(),
                        content: std::mem::take(&mut current),
                    });
                    current_len = 0;
                }
                for piece in split_long_text(block) {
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
                chunks.push(KnowledgeChunk {
                    heading: heading.clone(),
                    content: std::mem::take(&mut current),
                });
                current_len = 0;
            }
            if !current.is_empty() {
                current.push_str("\n\n");
                current_len += 2;
            }
            current.push_str(block);
            current_len += block_len;
        }
        if !current.trim().is_empty() {
            chunks.push(KnowledgeChunk {
                heading: heading.clone(),
                content: current,
            });
        }
    }
    chunks
}

fn flush_paragraph(paragraph: &mut Vec<String>, blocks: &mut Vec<String>) {
    if paragraph.is_empty() {
        return;
    }
    let text = paragraph.join("\n");
    let trimmed = text.trim();
    if !trimmed.is_empty() {
        blocks.push(trimmed.to_owned());
    }
    paragraph.clear();
}

fn flush_section(
    sections: &mut Vec<(String, Vec<String>)>,
    heading: &str,
    blocks: &mut Vec<String>,
) {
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
}

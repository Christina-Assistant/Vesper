use std::{
    fs,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{bail, Context, Result};
use reqwest::{redirect::Policy, Url};
use serde::Serialize;
use sqlx::{mysql::MySqlPoolOptions, MySqlPool, Row};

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

        Ok(())
    }

    pub(crate) async fn add_document(
        &self,
        title: &str,
        source: Option<&str>,
        content: &str,
    ) -> Result<(u64, usize)> {
        let document = KnowledgeSource {
            title: title.to_owned(),
            source: source.map(str::to_owned),
            content: content.to_owned(),
        };
        let mut inserted = self.add_documents(&[document]).await?;
        Ok(inserted.remove(0))
    }

    pub(crate) async fn add_documents(
        &self,
        documents: &[KnowledgeSource],
    ) -> Result<Vec<(u64, usize)>> {
        let mut transaction = self.pool.begin().await?;
        let mut inserted = Vec::with_capacity(documents.len());
        for document in documents {
            let chunks = split_into_chunks(&document.content);
            let result =
                sqlx::query("INSERT INTO vesper_knowledge_documents (title, source) VALUES (?, ?)")
                    .bind(&document.title)
                    .bind(document.source.as_deref())
                    .execute(&mut *transaction)
                    .await?;
            let document_id = result.last_insert_id();

            for (index, chunk) in chunks.iter().enumerate() {
                sqlx::query(
                    "INSERT INTO vesper_knowledge_chunks (document_id, chunk_index, content)
                     VALUES (?, ?, ?)",
                )
                .bind(document_id)
                .bind(index as u32)
                .bind(chunk)
                .execute(&mut *transaction)
                .await?;
            }
            inserted.push((document_id, chunks.len()));
        }

        transaction.commit().await?;
        Ok(inserted)
    }

    pub(crate) async fn delete_document(&self, document_id: u64) -> Result<bool> {
        let result = sqlx::query("DELETE FROM vesper_knowledge_documents WHERE id = ?")
            .bind(document_id)
            .execute(&self.pool)
            .await?;
        Ok(result.rows_affected() > 0)
    }

    pub(crate) async fn search(&self, query: &str, limit: u8) -> Result<Vec<KnowledgeHit>> {
        let rows = sqlx::query(
            "SELECT d.id AS document_id, d.title, d.source, c.chunk_index, c.content,
                    MATCH(c.content) AGAINST (? IN NATURAL LANGUAGE MODE) AS score
             FROM vesper_knowledge_chunks c
             JOIN vesper_knowledge_documents d ON d.id = c.document_id
             WHERE MATCH(c.content) AGAINST (? IN NATURAL LANGUAGE MODE)
             ORDER BY score DESC
             LIMIT ?",
        )
        .bind(query)
        .bind(query)
        .bind(i64::from(limit))
        .fetch_all(&self.pool)
        .await
        .context("Failed to search the MySQL knowledge base")?;

        rows.into_iter()
            .map(|row| {
                Ok(KnowledgeHit {
                    document_id: row.try_get("document_id")?,
                    title: row.try_get("title")?,
                    source: row.try_get("source")?,
                    chunk_index: row.try_get("chunk_index")?,
                    content: row.try_get("content")?,
                    score: row.try_get("score")?,
                })
            })
            .collect()
    }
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
        let content = if is_html_file(&path) {
            html_to_text(&raw)
        } else {
            raw.trim_start_matches('\u{feff}').trim().to_owned()
        };
        if content.trim().is_empty() || content.len() > MAX_SOURCE_BYTES {
            bail!("source text must contain 1 to 1000000 bytes");
        }

        let title = path
            .file_name()
            .context("source file has no filename")?
            .to_string_lossy()
            .into_owned();
        let source = path
            .strip_prefix(&root)
            .context("source path is outside the ingestion root")?
            .to_string_lossy()
            .replace('\\', "/");
        sources.push(KnowledgeSource {
            title,
            source: Some(source),
            content,
        });
    }
    Ok(sources)
}

pub(crate) async fn fetch_web_source(requested_url: &str) -> Result<KnowledgeSource> {
    let mut url = Url::parse(requested_url).context("invalid webpage URL")?;
    for redirect_count in 0..=MAX_REDIRECTS {
        let address = validate_public_url(&url).await?;
        let host = url.host_str().context("URL has no host")?.to_owned();
        let client = reqwest::Client::builder()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(15))
            .user_agent("Vesper-Knowledge-Importer/1.0")
            .resolve(&host, address)
            .build()?;
        let mut response = client
            .get(url.clone())
            .header(reqwest::header::ACCEPT, "text/html,text/plain;q=0.9")
            .send()
            .await
            .context("failed to fetch webpage")?;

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
            .to_ascii_lowercase();
        let is_html = content_type.starts_with("text/html");
        if !is_html && !content_type.starts_with("text/plain") {
            bail!("webpage must return text/html or text/plain");
        }

        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.context("failed to read webpage")? {
            if body.len() + chunk.len() > MAX_SOURCE_BYTES {
                bail!("webpage exceeds the 1 MiB limit");
            }
            body.extend_from_slice(&chunk);
        }
        let raw = String::from_utf8_lossy(&body);
        let content = if is_html {
            html_to_text(&raw)
        } else {
            raw.trim_start_matches('\u{feff}').trim().to_owned()
        };
        if content.trim().is_empty() {
            bail!("webpage contains no readable text");
        }

        let title = url
            .path_segments()
            .and_then(|mut segments| segments.find(|segment| !segment.is_empty()))
            .unwrap_or_else(|| url.host_str().unwrap_or("webpage"))
            .to_owned();
        return Ok(KnowledgeSource {
            title: title.chars().take(255).collect(),
            source: Some(url.to_string()),
            content,
        });
    }
    bail!("webpage exceeded the redirect limit")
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
    if addresses.is_empty() || addresses.iter().any(|address| !is_public_ip(address.ip())) {
        bail!("webpage host must resolve only to public IP addresses");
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

fn html_to_text(html: &str) -> String {
    let mut text = String::new();
    let mut remaining = html;
    let mut skipped_element: Option<String> = None;

    while let Some(tag_start) = remaining.find('<') {
        if skipped_element.is_none() {
            text.push_str(&remaining[..tag_start]);
        }
        remaining = &remaining[tag_start + 1..];

        if remaining.starts_with("!--") {
            if let Some(comment_end) = remaining.find("-->") {
                remaining = &remaining[comment_end + 3..];
                continue;
            }
            break;
        }

        let Some(tag_end) = remaining.find('>') else {
            break;
        };
        let tag = remaining[..tag_end].trim();
        let closing = tag.starts_with('/');
        let name = tag
            .trim_start_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches('/')
            .to_ascii_lowercase();

        if let Some(skipped) = skipped_element.as_ref() {
            if closing && name == *skipped {
                skipped_element = None;
            }
        } else if !closing && matches!(name.as_str(), "script" | "style" | "noscript") {
            skipped_element = Some(name);
        } else if matches!(
            name.as_str(),
            "br" | "p" | "div" | "li" | "h1" | "h2" | "h3" | "tr"
        ) {
            text.push(' ');
        }
        remaining = &remaining[tag_end + 1..];
    }
    if skipped_element.is_none() {
        text.push_str(remaining);
    }

    decode_html_entities(&text)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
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

fn split_into_chunks(text: &str) -> Vec<String> {
    let chars = text.trim().chars().collect::<Vec<_>>();
    if chars.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let end = (start + CHUNK_SIZE).min(chars.len());
        chunks.push(chars[start..end].iter().collect());
        if end == chars.len() {
            break;
        }
        start = end - CHUNK_OVERLAP;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, net::Ipv6Addr, time::SystemTime};

    #[test]
    fn chunks_are_overlapped_and_unicode_safe() {
        let text = "知".repeat(CHUNK_SIZE + 1);
        let chunks = split_into_chunks(&text);

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].chars().count(), CHUNK_SIZE);
        assert_eq!(chunks[1].chars().count(), CHUNK_OVERLAP + 1);
        assert!(chunks[0].ends_with(&chunks[1][..CHUNK_OVERLAP * "知".len()]));
    }

    #[test]
    fn empty_documents_have_no_chunks() {
        assert!(split_into_chunks(" \n\t ").is_empty());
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
        fs::write(docs.join("notes.md"), "  knowledge text  ").unwrap();
        fs::write(
            docs.join("page.html"),
            "<html><script>secret()</script><p>A &amp; B</p></html>",
        )
        .unwrap();

        let sources = read_local_sources(&root, "docs").unwrap();
        assert_eq!(sources.len(), 2);
        assert!(sources
            .iter()
            .any(|source| source.content == "knowledge text"));
        assert!(sources.iter().any(|source| source.content == "A & B"));
        assert!(!sources
            .iter()
            .any(|source| source.content.contains("secret")));

        fs::remove_dir_all(root).unwrap();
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

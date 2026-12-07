use std::{
    collections::HashMap,
    fs,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

const MAX_FILE_BYTES: u64 = 1_048_576;

pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn parameters(&self) -> Value;
    fn execute(&self, arguments: Value) -> Result<Value>;
}

#[derive(Default)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn with_file_tools(workspace: impl AsRef<Path>) -> Result<Self> {
        let workspace =
            fs::canonicalize(workspace.as_ref()).context("failed to resolve VESPER_WORKSPACE")?;
        if !workspace.is_dir() {
            bail!("VESPER_WORKSPACE must be a directory");
        }

        let mut registry = Self::default();
        registry.register(ListFiles {
            workspace: workspace.clone(),
        })?;
        registry.register(ReadFile {
            workspace: workspace.clone(),
        })?;
        registry.register(WriteFile { workspace })?;
        Ok(registry)
    }

    pub fn register<T: Tool + 'static>(&mut self, tool: T) -> Result<()> {
        let name = tool.name();
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        {
            bail!("tool name must contain only ASCII letters, numbers, underscores, or hyphens");
        }
        if self.tools.contains_key(name) {
            bail!("tool is already registered: {name}");
        }
        self.tools.insert(name.to_owned(), Arc::new(tool));
        Ok(())
    }

    pub fn definitions(&self) -> Vec<Value> {
        let mut tools: Vec<_> = self
            .tools
            .values()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name(),
                        "description": tool.description(),
                        "parameters": tool.parameters()
                    }
                })
            })
            .collect();
        tools.sort_by(|left, right| {
            left["function"]["name"]
                .as_str()
                .cmp(&right["function"]["name"].as_str())
        });
        tools
    }

    pub fn call(&self, name: &str, arguments: Value) -> Result<Value> {
        let tool = self
            .tools
            .get(name)
            .with_context(|| format!("unknown tool: {name}"))?;
        tool.execute(arguments)
    }
}

struct ListFiles {
    workspace: PathBuf,
}

impl Tool for ListFiles {
    fn name(&self) -> &'static str {
        "list_files"
    }

    fn description(&self) -> &'static str {
        "List entries in a workspace directory (not recursive)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Workspace-relative directory; defaults to ." }
            },
            "additionalProperties": false
        })
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let relative = optional_path(&arguments, ".")?;
        let directory = resolve_existing(&self.workspace, &relative)?;
        if !directory.is_dir() {
            bail!("path is not a directory");
        }

        let mut entries = Vec::new();
        for entry in fs::read_dir(&directory).context("failed to read directory")? {
            let entry = entry.context("failed to read directory entry")?;
            let resolved = fs::canonicalize(entry.path()).context("failed to resolve entry")?;
            ensure_in_workspace(&self.workspace, &resolved)?;
            let metadata = fs::metadata(&resolved).context("failed to read entry metadata")?;
            entries.push(json!({
                "name": entry.file_name().to_string_lossy(),
                "kind": if metadata.is_dir() { "directory" } else if metadata.is_file() { "file" } else { "other" }
            }));
        }
        entries.sort_by(|left, right| left["name"].as_str().cmp(&right["name"].as_str()));
        Ok(json!({ "path": relative, "entries": entries }))
    }
}

struct ReadFile {
    workspace: PathBuf,
}

impl Tool for ReadFile {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a UTF-8 text file up to 1 MiB from the workspace."
    }

    fn parameters(&self) -> Value {
        file_path_schema()
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let relative = required_path(&arguments)?;
        let path = resolve_existing(&self.workspace, &relative)?;
        if !path.is_file() {
            bail!("path is not a file");
        }
        let metadata = fs::metadata(&path).context("failed to read file metadata")?;
        if metadata.len() > MAX_FILE_BYTES {
            bail!("file exceeds the 1 MiB limit");
        }
        let content = fs::read_to_string(path).context("failed to read UTF-8 text file")?;
        Ok(json!({ "path": relative, "content": content }))
    }
}

struct WriteFile {
    workspace: PathBuf,
}

impl Tool for WriteFile {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Create or replace a UTF-8 text file up to 1 MiB in the workspace."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Workspace-relative file path" },
                "content": { "type": "string", "description": "Complete replacement file contents" }
            },
            "required": ["path", "content"],
            "additionalProperties": false
        })
    }

    fn execute(&self, arguments: Value) -> Result<Value> {
        let relative = required_path(&arguments)?;
        let content = arguments
            .get("content")
            .and_then(Value::as_str)
            .context("content must be a string")?;
        if content.len() as u64 > MAX_FILE_BYTES {
            bail!("content exceeds the 1 MiB limit");
        }

        let target = self.workspace.join(&relative);
        let parent = target
            .parent()
            .context("file path has no parent directory")?;
        let resolved_parent =
            fs::canonicalize(parent).context("parent directory does not exist")?;
        ensure_in_workspace(&self.workspace, &resolved_parent)?;

        match fs::symlink_metadata(&target) {
            Ok(_) => {
                let resolved_target =
                    fs::canonicalize(&target).context("failed to resolve target")?;
                ensure_in_workspace(&self.workspace, &resolved_target)?;
                if !resolved_target.is_file() {
                    bail!("target is not a regular file");
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("failed to inspect target"),
        }

        fs::write(&target, content).context("failed to write file")?;
        Ok(json!({ "path": relative, "bytes_written": content.len() }))
    }
}

fn file_path_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "path": { "type": "string", "description": "Workspace-relative file path" }
        },
        "required": ["path"],
        "additionalProperties": false
    })
}

fn required_path(arguments: &Value) -> Result<PathBuf> {
    let path = arguments
        .get("path")
        .and_then(Value::as_str)
        .context("path must be a string")?;
    if path.is_empty() {
        bail!("path must not be empty");
    }
    workspace_relative_path(path)
}

fn optional_path(arguments: &Value, default: &str) -> Result<PathBuf> {
    match arguments.get("path") {
        None => workspace_relative_path(default),
        Some(Value::String(path)) => workspace_relative_path(path),
        _ => bail!("path must be a string"),
    }
}

fn workspace_relative_path(path: &str) -> Result<PathBuf> {
    let path = Path::new(path);
    if path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir))
    {
        bail!("path must be workspace-relative and must not contain parent components");
    }
    Ok(path.to_path_buf())
}

fn resolve_existing(workspace: &Path, relative: &Path) -> Result<PathBuf> {
    let resolved = fs::canonicalize(workspace.join(relative)).context("path does not exist")?;
    ensure_in_workspace(workspace, &resolved)?;
    Ok(resolved)
}

fn ensure_in_workspace(workspace: &Path, path: &Path) -> Result<()> {
    if !path.starts_with(workspace) {
        bail!("path resolves outside the workspace");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, time::SystemTime};

    fn test_workspace() -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!("vesper-tools-{}-{unique}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn file_tools_read_write_and_list_within_workspace() {
        let workspace = test_workspace();
        let registry = ToolRegistry::with_file_tools(&workspace).unwrap();

        registry
            .call(
                "write_file",
                json!({ "path": "notes.txt", "content": "hello" }),
            )
            .unwrap();
        let read = registry
            .call("read_file", json!({ "path": "notes.txt" }))
            .unwrap();
        assert_eq!(read["content"], "hello");

        let listed = registry.call("list_files", json!({})).unwrap();
        assert_eq!(listed["entries"][0]["name"], "notes.txt");

        fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn file_tools_reject_parent_traversal() {
        let workspace = test_workspace();
        let registry = ToolRegistry::with_file_tools(&workspace).unwrap();

        assert!(registry
            .call("read_file", json!({ "path": "../outside.txt" }))
            .is_err());
        assert!(registry
            .call(
                "write_file",
                json!({ "path": "../outside.txt", "content": "no" }),
            )
            .is_err());

        fs::remove_dir_all(workspace).unwrap();
    }

    #[test]
    fn tool_registration_rejects_duplicate_names() {
        struct Dummy;
        impl Tool for Dummy {
            fn name(&self) -> &'static str {
                "dummy"
            }
            fn description(&self) -> &'static str {
                "test tool"
            }
            fn parameters(&self) -> Value {
                json!({ "type": "object" })
            }
            fn execute(&self, _arguments: Value) -> Result<Value> {
                Ok(json!({ "ok": true }))
            }
        }

        let mut registry = ToolRegistry::default();
        registry.register(Dummy).unwrap();
        assert!(registry.register(Dummy).is_err());
    }
}

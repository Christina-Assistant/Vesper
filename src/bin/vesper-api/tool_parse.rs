//! Parsing Qwen `<tool_call>` output, both whole and incrementally while streaming.

use serde_json::{json, Value};

use crate::protocol::{default_tool_call_type, new_id, FunctionCall, ToolCall};

pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";

fn fresh_call_id() -> String {
    new_id("call")
}

/// 解析 Qwen 输出的 `<tool_call>{"name":..., "arguments":{...}}</tool_call>` 块。
/// 返回（去掉工具块后的文本, 工具调用列表）；无法解析的块原样保留为文本。
pub fn parse_tool_calls(raw: &str) -> (String, Vec<ToolCall>) {
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut rest = raw;

    while let Some(start) = rest.find(TOOL_CALL_OPEN) {
        text.push_str(&rest[..start]);
        let after = &rest[start + TOOL_CALL_OPEN.len()..];
        let Some(end) = after.find(TOOL_CALL_CLOSE) else {
            text.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = strip_code_fence(&after[..end]);
        rest = &after[end + TOOL_CALL_CLOSE.len()..];

        match parse_single_tool_call(inner) {
            Some(mut call) => {
                if call.id.trim().is_empty() {
                    call.id = fresh_call_id();
                }
                calls.push(call);
            }
            None => {
                text.push_str(TOOL_CALL_OPEN);
                text.push_str(inner);
                text.push_str(TOOL_CALL_CLOSE);
            }
        }
    }
    text.push_str(rest);

    // 有些微调后的模型会省略 <tool_call> 包裹、直接输出一个 JSON 对象——有时还套在
    // ```json 代码围栏里；整段输出（去掉围栏后）恰好是 {"name": ..., "arguments": ...}
    // 时也识别成工具调用。
    let mut cleaned = text.trim().to_owned();
    let candidate = strip_code_fence(&cleaned);
    if calls.is_empty() && candidate.starts_with('{') {
        if let Some(mut call) = parse_single_tool_call(candidate) {
            if call.id.trim().is_empty() {
                call.id = fresh_call_id();
            }
            calls.push(call);
            cleaned.clear();
        }
    }
    (cleaned, calls)
}

/// 去掉包裹整段文本的 Markdown 代码围栏（```json ... ``` 或 ``` ... ```）。
pub fn strip_code_fence(text: &str) -> &str {
    let trimmed = text.trim();
    let without_open = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed);
    without_open
        .strip_suffix("```")
        .unwrap_or(without_open)
        .trim()
}

fn parse_single_tool_call(inner: &str) -> Option<ToolCall> {
    let value: Value = serde_json::from_str(inner).ok()?;
    let name = value.get("name").and_then(Value::as_str)?.trim();
    if name.is_empty() {
        return None;
    }
    let arguments = match value.get("arguments").or_else(|| value.get("parameters")) {
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
        None => "{}".to_owned(),
    };
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    Some(ToolCall {
        id,
        kind: default_tool_call_type(),
        function: FunctionCall {
            name: name.to_owned(),
            arguments,
        },
    })
}

/// 把工具调用参数（JSON 字符串）转成 JSON 对象，供 Anthropic tool_use.input 或本地执行使用。
pub fn tool_arguments_object(arguments: &str) -> Value {
    match serde_json::from_str::<Value>(arguments.trim()) {
        Ok(value @ Value::Object(_)) => value,
        Ok(other) => json!({ "value": other }),
        Err(_) => json!({ "raw": arguments }),
    }
}

/// Splits a streaming completion into text that is safe to show immediately and a held
/// tail that may contain tool calls.
///
/// Before this, any request with tools was fully buffered and streamed in one burst at
/// the end. Now ordinary text streams token by token; output is only held back from the
/// first `<tool_call>` on, while a suffix could still become `<tool_call>`, or when the
/// whole output looks like a bare / fenced JSON tool call (decided at the end).
pub struct ToolStreamSplitter {
    tools_enabled: bool,
    raw: String,
    /// Bytes of `raw` already released as text.
    emitted: usize,
    /// Stop releasing text; the rest is resolved by [`ToolStreamSplitter::finish`].
    holding: bool,
}

/// What to do with the start of the output, before anything was released.
enum Opening {
    /// Not enough output yet to decide.
    Undecided,
    /// Possibly a bare or fenced JSON tool call: hold everything.
    Hold,
    /// Ordinary text.
    Stream,
}

impl ToolStreamSplitter {
    pub fn new(tools_enabled: bool) -> Self {
        Self {
            tools_enabled,
            raw: String::new(),
            emitted: 0,
            holding: false,
        }
    }

    /// Feeds one delta and returns the text that can be shown now (possibly empty).
    pub fn push(&mut self, delta: &str) -> String {
        self.raw.push_str(delta);
        if !self.tools_enabled {
            return self.release_all();
        }
        if self.holding {
            return String::new();
        }
        if self.emitted == 0 {
            match classify_opening(&self.raw) {
                Opening::Undecided => return String::new(),
                Opening::Hold => {
                    self.holding = true;
                    return String::new();
                }
                Opening::Stream => {}
            }
        }

        let pending = &self.raw[self.emitted..];
        if let Some(position) = pending.find(TOOL_CALL_OPEN) {
            let text = pending[..position].to_owned();
            self.emitted += position;
            self.holding = true;
            return text;
        }
        let keep = partial_suffix_len(pending, TOOL_CALL_OPEN);
        let cut = pending.len() - keep;
        let text = pending[..cut].to_owned();
        self.emitted += cut;
        text
    }

    /// Resolves the held tail: returns `(remaining text, tool calls)`. When no tool call
    /// is found the tail is returned verbatim so streamed + tail == raw output.
    pub fn finish(&mut self) -> (String, Vec<ToolCall>) {
        let rest = self.raw[self.emitted..].to_owned();
        self.emitted = self.raw.len();
        if !self.tools_enabled || rest.is_empty() {
            return (rest, Vec::new());
        }
        let (text, calls) = parse_tool_calls(&rest);
        if calls.is_empty() {
            (rest, calls)
        } else {
            (text, calls)
        }
    }

    fn release_all(&mut self) -> String {
        let text = self.raw[self.emitted..].to_owned();
        self.emitted = self.raw.len();
        text
    }
}

fn classify_opening(raw: &str) -> Opening {
    let trimmed = raw.trim_start();
    if trimmed.is_empty() {
        return Opening::Undecided;
    }
    if trimmed.starts_with('{') {
        return Opening::Hold;
    }
    if "```".starts_with(trimmed) {
        // "`" or "``": could still become a fence.
        return Opening::Undecided;
    }
    let Some(after_ticks) = trimmed.strip_prefix("```") else {
        return Opening::Stream;
    };
    let Some(newline) = after_ticks.find('\n') else {
        // The info string ("json", "rust", ...) is not complete yet.
        return if after_ticks.len() > 32 {
            Opening::Stream
        } else {
            Opening::Undecided
        };
    };
    let info = after_ticks[..newline].trim();
    if !(info.is_empty() || info.eq_ignore_ascii_case("json")) {
        // ```rust etc.: a code answer, stream it.
        return Opening::Stream;
    }
    match after_ticks[newline + 1..].trim_start().chars().next() {
        None => Opening::Undecided,
        Some('{') => Opening::Hold,
        Some(_) => Opening::Stream,
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of `tag`.
fn partial_suffix_len(text: &str, tag: &str) -> usize {
    let longest = tag.len().saturating_sub(1).min(text.len());
    (1..=longest)
        .rev()
        .find(|&length| {
            let start = text.len() - length;
            text.is_char_boundary(start) && tag.starts_with(&text[start..])
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tool_calls_extracts_text_and_multiple_calls() {
        let raw = "好的，我来计算。\n<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"expr\": \"12*7+5\"}}\n</tool_call>\n<tool_call>{\"id\": \"call_x\", \"name\": \"now\", \"arguments\": {}}</tool_call>";
        let (text, calls) = parse_tool_calls(raw);
        assert_eq!(text, "好的，我来计算。");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "calc");
        assert_eq!(calls[0].function.arguments, "{\"expr\":\"12*7+5\"}");
        assert!(!calls[0].id.is_empty());
        assert_eq!(calls[1].id, "call_x");
        assert_eq!(calls[1].function.name, "now");
        assert_eq!(calls[1].function.arguments, "{}");
    }

    #[test]
    fn generated_call_ids_are_unique() {
        let raw = "<tool_call>{\"name\": \"now\", \"arguments\": {}}</tool_call><tool_call>{\"name\": \"now\", \"arguments\": {}}</tool_call>";
        let (_, first) = parse_tool_calls(raw);
        let (_, second) = parse_tool_calls(raw);
        assert_ne!(first[0].id, first[1].id);
        assert_ne!(first[0].id, second[0].id);
    }

    #[test]
    fn parse_tool_calls_accepts_bare_json_object() {
        // 真实模型（vesper-code adapter）零样本时省略了 <tool_call> 标签，直接输出 JSON。
        let raw = "{\n  \"name\": \"calc\",\n  \"arguments\": {\n    \"expr\": \"12 * 7 + 5\"\n  }\n}";
        let (text, calls) = parse_tool_calls(raw);
        assert!(text.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "calc");
        assert_eq!(calls[0].function.arguments, "{\"expr\":\"12 * 7 + 5\"}");

        // 普通文本里的 JSON 不会被误伤
        let (text, calls) = parse_tool_calls("{\"hello\": \"world\"}");
        assert!(calls.is_empty());
        assert_eq!(text, "{\"hello\": \"world\"}");
    }

    #[test]
    fn parse_tool_calls_accepts_fenced_json_object() {
        // 模型经常把裸 JSON 工具调用包进 ```json 代码围栏。
        let raw = "```json\n{\n  \"name\": \"call_agent\",\n  \"arguments\": {\n    \"prompt\": \"hello\"\n  }\n}\n```";
        let (text, calls) = parse_tool_calls(raw);
        assert!(text.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "call_agent");
        assert_eq!(calls[0].function.arguments, "{\"prompt\":\"hello\"}");

        // 围栏里不是工具调用的 JSON 仍保留为文本
        let (text, calls) = parse_tool_calls("```json\n{\"hello\": \"world\"}\n```");
        assert!(calls.is_empty());
        assert!(text.contains("hello"));
    }

    #[test]
    fn parse_tool_calls_keeps_malformed_blocks_as_text() {
        let raw = "前言 <tool_call>{not json}</tool_call> 后记";
        let (text, calls) = parse_tool_calls(raw);
        assert!(calls.is_empty());
        assert!(text.contains("前言"));
        assert!(text.contains("<tool_call>{not json}</tool_call>"));
        assert!(text.contains("后记"));

        let (text, calls) = parse_tool_calls("只有一半的 <tool_call>{\"name\":\"calc\"");
        assert!(calls.is_empty());
        assert!(text.contains("只有一半的"));
    }

    /// Feeds `raw` in chunks of `size` chars; returns (streamed text, tail, calls).
    fn split(raw: &str, size: usize, tools: bool) -> (String, String, Vec<ToolCall>) {
        let mut splitter = ToolStreamSplitter::new(tools);
        let chars: Vec<char> = raw.chars().collect();
        let mut streamed = String::new();
        for chunk in chars.chunks(size) {
            streamed.push_str(&splitter.push(&chunk.iter().collect::<String>()));
        }
        let (tail, calls) = splitter.finish();
        (streamed, tail, calls)
    }

    #[test]
    fn splitter_streams_plain_text_and_reconstructs_it() {
        for size in [1, 2, 3, 7, 100] {
            let raw = "你好，这是普通回答 a < b，没有工具。";
            let (streamed, tail, calls) = split(raw, size, true);
            assert!(calls.is_empty());
            assert_eq!(format!("{streamed}{tail}"), raw, "chunk size {size}");
            assert!(streamed.len() >= raw.len() - 1, "text must not be held back");
        }
    }

    #[test]
    fn splitter_holds_tool_call_blocks() {
        for size in [1, 4, 9, 1000] {
            let raw = "我来算。\n<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"expr\": \"1+1\"}}\n</tool_call>";
            let (streamed, tail, calls) = split(raw, size, true);
            assert_eq!(streamed, "我来算。\n", "chunk size {size}");
            assert!(tail.is_empty());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].function.name, "calc");
        }
    }

    #[test]
    fn splitter_holds_bare_and_fenced_json() {
        for raw in [
            "{\"name\": \"now\", \"arguments\": {}}",
            "  ```json\n{\"name\": \"now\", \"arguments\": {}}\n```",
            "```\n{\"name\": \"now\", \"arguments\": {}}\n```",
        ] {
            for size in [1, 5, 1000] {
                let (streamed, tail, calls) = split(raw, size, true);
                assert!(streamed.is_empty(), "{raw:?} / {size}");
                assert!(tail.is_empty());
                assert_eq!(calls.len(), 1);
            }
        }
        // JSON that is not a tool call comes back verbatim at the end.
        let (streamed, tail, calls) = split("{\"hello\": 1}", 3, true);
        assert!(calls.is_empty());
        assert_eq!(format!("{streamed}{tail}"), "{\"hello\": 1}");
    }

    #[test]
    fn splitter_streams_code_answers() {
        let raw = "```rust\nfn main() {}\n```";
        let (streamed, tail, calls) = split(raw, 2, true);
        assert!(calls.is_empty());
        assert_eq!(format!("{streamed}{tail}"), raw);
        assert!(streamed.len() >= raw.len() - TOOL_CALL_OPEN.len());
    }

    #[test]
    fn splitter_without_tools_passes_everything_through() {
        let raw = "<tool_call>{\"name\": \"now\"}</tool_call>";
        let (streamed, tail, calls) = split(raw, 3, false);
        assert_eq!(streamed, raw);
        assert!(tail.is_empty());
        assert!(calls.is_empty());
    }

    #[test]
    fn partial_suffix_detection() {
        assert_eq!(partial_suffix_len("abc <tool", TOOL_CALL_OPEN), 5);
        assert_eq!(partial_suffix_len("abc <", TOOL_CALL_OPEN), 1);
        assert_eq!(partial_suffix_len("abc", TOOL_CALL_OPEN), 0);
        assert_eq!(partial_suffix_len("中文<tool_call", TOOL_CALL_OPEN), 10);
        assert_eq!(partial_suffix_len("中文<tool_cal", TOOL_CALL_OPEN), 9);
    }
}

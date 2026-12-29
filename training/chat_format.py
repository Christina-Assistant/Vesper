"""Torch-free helpers shared by the inference worker, training scripts and tests.

Everything here must stay importable without torch / transformers so it can be
unit-tested on machines without a GPU stack. The message normalization is the
single source of truth for how OpenAI-style messages become the structure the
Qwen chat template expects; training and inference must render identically.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Must match `TOOL_ANSWER_HINT` in src/bin/vesper-api/protocol.rs byte-for-byte. The server
# injects it as (or appends it to) the system message whenever the conversation
# already contains a tool result, so the final-answer turn is generated under this
# system prompt. Training renders that turn the same way.
# (test_chat_format.py checks the Rust source to catch drift.)
TOOL_ANSWER_HINT = (
    "工具结果已经返回。请根据工具返回的结果，用中文简洁地回答用户的问题；除非确有必要，不要再调用工具。"
)

DEFAULT_TOOLS = ("calc", "now", "call_agent")
"""Tool set used by both SFT data generation and evaluation by default."""

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}

IM_END = "<|im_end|>"


def vesper_api_headers() -> dict:
    """JSON headers for calls to the Vesper API.

    Sends `Authorization: Bearer $VESPER_API_TOKEN` when that variable is set (the API
    then requires it on every /v1/* route).
    """
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("VESPER_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def default_model_dir() -> Path:
    """Root for HF cache, adapters and checkpoints.

    `VESPER_MODEL_DIR` wins; otherwise `C:\\Vesper-model` on Windows (historical
    default) and `~/Vesper-model` elsewhere.
    """
    configured = os.environ.get("VESPER_MODEL_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    if sys.platform == "win32":
        return Path(r"C:\Vesper-model")
    return Path.home() / "Vesper-model"


def setup_hf_home() -> None:
    """Point HF_HOME at the model dir unless the user already configured it."""
    os.environ.setdefault("HF_HOME", str(default_model_dir() / "huggingface"))


def normalize_messages(messages):
    """把 OpenAI 风格的消息转成 Qwen 聊天模板需要的结构。

    - assistant 可以带 tool_calls，arguments 在模板里必须是 JSON 对象（不是字符串）；
    - tool 消息是工具执行结果，模板会自动包成 <tool_response>...</tool_response>；
    - content 为 None（只发 tool_calls 的 assistant 消息）按空串处理。
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must contain at least one item")

    normalized = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            raise ValueError("message role must be system, user, assistant, or tool")

        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError("message content must be a string")

        tool_calls = message.get("tool_calls")
        if role == "assistant" and tool_calls:
            if not isinstance(tool_calls, list):
                raise ValueError("assistant tool_calls must be a list")
            converted = []
            for call in tool_calls:
                if not isinstance(call, dict):
                    raise ValueError("each tool call must be an object")
                function = call.get("function") if isinstance(call.get("function"), dict) else call
                name = function.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError("tool call function name must be a non-empty string")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments) if arguments.strip() else {}
                    except json.JSONDecodeError:
                        arguments = {"_raw_arguments": arguments}
                if not isinstance(arguments, dict):
                    arguments = {"_value": arguments}
                converted.append(
                    {
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                )
            normalized.append({"role": "assistant", "content": content, "tool_calls": converted})
        elif role == "tool":
            normalized.append({"role": "tool", "content": content})
        else:
            normalized.append({"role": role, "content": content})
    return normalized


def normalize_tools(tools):
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    if not tools:
        return None
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("each tool must be an object")
    return tools


# ---------------------------------------------------------------------------
# Server-equivalent prompt construction (mirrors src/bin/vesper-api/agent.rs)
# ---------------------------------------------------------------------------


def server_tool_content(result) -> str:
    """Serialize a tool result the way the Rust agent loop does (`Value::to_string`).

    serde_json is built with `preserve_order` (explicit in Cargo.toml), so key
    order is insertion order, output is compact and non-ASCII is not escaped.
    """
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def canonical_tool_content(content: str) -> str:
    """Re-serialize JSON tool content into the server format; leave other text alone."""
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return content
    return server_tool_content(parsed)


def apply_tool_answer_hint(messages: list[dict]) -> list[dict]:
    """Python port of `append_tool_answer_hint` (returns a new list)."""
    if not any(message.get("role") == "tool" for message in messages):
        return list(messages)
    result = [dict(message) for message in messages]
    for message in result:
        if message.get("role") == "system":
            content = message.get("content") or ""
            if TOOL_ANSWER_HINT not in content:
                message["content"] = f"{content}\n\n{TOOL_ANSWER_HINT}" if content else TOOL_ANSWER_HINT
            return result
    return [{"role": "system", "content": TOOL_ANSWER_HINT}, *result]


def build_step_examples(messages: list[dict]) -> list[tuple[list[dict], dict]]:
    """Split one trajectory into per-assistant-turn (prompt, target) pairs.

    `/v1/agent` generates every assistant turn from its own prompt: the history so
    far, plus the tool-answer system hint once a tool result exists. Training each
    assistant turn against exactly that prompt keeps train and inference aligned
    (a single whole-conversation render cannot: the system prompt differs between
    the first tool-call turn and the final answer turn).
    """
    examples = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        prompt = apply_tool_answer_hint(messages[:index])
        if not prompt:
            continue
        examples.append((prompt, message))
    return examples


def to_server_history(messages: list[dict]) -> list[dict]:
    """Normalize a recorded trajectory and canonicalize tool results."""
    normalized = normalize_messages(messages)
    for message in normalized:
        if message["role"] == "tool":
            message["content"] = canonical_tool_content(message["content"])
    return normalized


# ---------------------------------------------------------------------------
# Label masking (assistant-only loss)
# ---------------------------------------------------------------------------


def completion_text(prompt_text: str, full_text: str, end_marker: str = IM_END) -> str:
    """Return the part of `full_text` that the model must generate after `prompt_text`.

    Keeps everything up to and including the first `end_marker` (the EOS the model
    should learn to emit) and drops the template's trailing newline.
    """
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template render is not prefix-stable; cannot locate the assistant span")
    completion = full_text[len(prompt_text):]
    cut = completion.find(end_marker)
    if cut < 0:
        raise ValueError(f"assistant turn does not end with {end_marker!r}")
    return completion[: cut + len(end_marker)]


def mask_completion(prompt_ids: list[int], completion_ids: list[int], max_length: int) -> dict | None:
    """Concatenate prompt + completion; labels are -100 on the prompt.

    Truncation drops the oldest prompt tokens (keeping the full completion), which
    matches what matters for learning the next turn. Returns None if the completion
    alone does not fit.
    """
    if not completion_ids or len(completion_ids) >= max_length:
        return None
    room = max_length - len(completion_ids)
    prompt_ids = prompt_ids[-room:] if len(prompt_ids) > room else list(prompt_ids)
    input_ids = list(prompt_ids) + list(completion_ids)
    labels = [-100] * len(prompt_ids) + list(completion_ids)
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def encode_turn(tokenizer, prompt_messages, target_message, tools, max_length: int) -> dict | None:
    """Tokenize one (prompt, assistant target) pair with assistant-only labels.

    The prompt is tokenized exactly as the inference worker does
    (`add_generation_prompt=True`); the completion is tokenized separately so the
    prompt/completion boundary matches generation token-for-token.
    """
    kwargs = {"tools": tools} if tools else {}
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True, **kwargs
    )
    full_text = tokenizer.apply_chat_template(
        [*prompt_messages, target_message], tokenize=False, add_generation_prompt=False, **kwargs
    )
    completion = completion_text(prompt_text, full_text)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    return mask_completion(prompt_ids, completion_ids, max_length)


def pad_batch(features: list[dict], pad_token_id: int) -> dict:
    """Right-pad a batch of encoded examples (labels padded with -100)."""
    longest = max(len(feature["input_ids"]) for feature in features)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for feature in features:
        gap = longest - len(feature["input_ids"])
        batch["input_ids"].append(list(feature["input_ids"]) + [pad_token_id] * gap)
        batch["attention_mask"].append(list(feature["attention_mask"]) + [0] * gap)
        batch["labels"].append(list(feature["labels"]) + [-100] * gap)
    return batch


def training_arguments(arguments_class, **kwargs):
    """Build TrainingArguments, dropping/renaming kwargs this transformers version lacks.

    Gradient checkpointing has been spelled `gradient_checkpointing` for years; some
    newer releases also accept `activation_checkpointing`. Pass whichever exists.
    """
    import dataclasses

    fields = {field.name for field in dataclasses.fields(arguments_class)}
    if "gradient_checkpointing" in kwargs and "gradient_checkpointing" not in fields:
        if "activation_checkpointing" in fields:
            kwargs["activation_checkpointing"] = kwargs.pop("gradient_checkpointing")
            if "gradient_checkpointing_kwargs" in kwargs:
                kwargs["activation_checkpointing_kwargs"] = kwargs.pop("gradient_checkpointing_kwargs")
    if "eval_strategy" in kwargs and "eval_strategy" not in fields and "evaluation_strategy" in fields:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    accepted = {key: value for key, value in kwargs.items() if key in fields}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        print(f"[training_arguments] ignoring unsupported options: {dropped}")
    return arguments_class(**accepted)

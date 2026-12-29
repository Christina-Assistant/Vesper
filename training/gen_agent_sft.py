#!/usr/bin/env python3
"""自进化流水线第 1 步：用 Claude 教师模型生成工具调用 SFT 轨迹（JSONL）。

流程：种子任务 → 调 Anthropic Messages API（教师模型，带 Vesper 的工具定义）→
教师返回 tool_use 时由本脚本通过 Vesper `POST /v1/tools/call` 真正执行工具 →
把 tool_result 回填继续，直到教师给出最终回答 → 整理成 Qwen tool-call 格式写入 JSONL。

种子 = 少量内置种子 + `--num-seeds` 条程序化生成的种子（随机算式、中英文改写、
时间查询、无需工具的问题、call_agent 委托，见 agent_tasks.py）+ 可选 `--seed-file`。
与评测集（data/eval_cases.jsonl）归一化后相同的种子会被丢弃，避免评测泄漏。

用法：

    py training/gen_agent_sft.py --api http://127.0.0.1:8000 \
        --out data/agent_tool_sft.jsonl --num-seeds 300 --seed 7
    py training/gen_agent_sft.py --dry-run --num-seeds 300   # 只打印种子，不调用 API

凭证：ANTHROPIC_API_KEY（或 ANTHROPIC_AUTH_TOKEN）；端点：ANTHROPIC_BASE_URL（可选）；
教师模型：--teacher-model、VESPER_TEACHER_MODEL、ANTHROPIC_MODEL，默认 claude-opus-5-5。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_tasks import DEFAULT_EVAL_CASES, EvalLeakFilter, generate_seeds, load_eval_cases, normalize_prompt  # noqa: E402
from chat_format import DEFAULT_TOOLS, server_tool_content, vesper_api_headers  # noqa: E402

# Hand-written seeds that are NOT in the eval set (the former eval-identical ones
# were removed; see data/eval_cases.jsonl for the held-out prompts).
SEEDS = [
    ("请用 calc 工具计算 144 / 12 + 8，并给出结果。", "calc"),
    ("用 calc 工具计算 -3 + 10 / 4 等于多少？", "calc"),
    ("请用 now 工具查一下当前的 Unix 时间戳和 UTC 时间。", "now"),
    ("用 now 工具告诉我现在 UTC 日期是几号。", "now"),
    ("请用 calc 工具计算 10 / 0，并把工具返回的结果或错误告诉用户。", "calc_error"),
    ("用一句话解释什么是 Rust 的所有权。", "no_tool_open"),
    ("直接回答：HTTP 状态码 404 表示什么？", "no_tool_fact"),
]
SEED_TOOLS = {"calc": "calc", "calc_error": "calc", "now": "now"}

TEACHER_SYSTEM = (
    "你是一个善于使用工具的助手。遇到需要计算或查询当前时间的问题时，优先调用提供的工具；"
    "需要翻译、解释等子任务且用户要求委托时，使用 call_agent 工具；"
    "如果问题不需要工具，就直接简洁回答。拿到工具结果后，根据结果用简洁的中文给出最终回答，"
    "不要编造工具结果，也不要复述内部地址或调试信息。"
)


class ToolError(RuntimeError):
    """A tool call rejected by Vesper; `str(error)` is the clean message."""


def http_json(url: str, payload: dict, headers: dict, timeout: int = 120) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        raise RuntimeError(f"POST {url} -> HTTP {error.code}: {body[:500]}") from None


def api_get(base: str, path: str) -> dict:
    request = urllib.request.Request(base + path, headers=vesper_api_headers())
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def api_error_message(body: str) -> str:
    """Extract `error.message` from a Vesper/OpenAI-style error body."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body.strip()[:300] or "tool call failed"
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return error["message"]
    if isinstance(error, str):
        return error
    return body.strip()[:300]


def call_tool(base: str, name: str, arguments: dict, timeout: int = 120) -> dict:
    """Run a tool via Vesper. Tool-level failures become {"error": "<message>"}.

    Only the tool's own message is kept (e.g. "division by zero"), never the URL or
    HTTP status: the server's /v1/agent loop feeds the model just the error text,
    so the training data must look the same.
    """
    data = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base + "/v1/tools/call", data=data, method="POST", headers=vesper_api_headers()
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))["result"]
    except urllib.error.HTTPError as error:
        if 400 <= error.code < 500:
            return {"error": api_error_message(error.read().decode("utf-8", "replace"))}
        raise ToolError(f"Vesper returned HTTP {error.code} for tool {name}") from None


def anthropic_headers() -> dict:
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
    if api_key:
        headers["x-api-key"] = api_key
    elif auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    else:
        raise SystemExit("需要 ANTHROPIC_API_KEY 或 ANTHROPIC_AUTH_TOKEN 才能调用教师模型")
    return headers


def teacher_endpoint() -> str:
    base = os.environ.get("ANTHROPIC_BASE_URL", "").strip().rstrip("/")
    if not base:
        base = "https://api.anthropic.com"
    if base.endswith("/v1"):
        return base + "/messages"
    return base + "/v1/messages"


def teacher_model(cli_model: str | None) -> str:
    for candidate in (
        cli_model,
        os.environ.get("VESPER_TEACHER_MODEL"),
        os.environ.get("ANTHROPIC_MODEL"),
    ):
        if candidate and candidate.strip():
            return candidate.strip()
    return "claude-opus-5-5"


def to_anthropic_tool(definition: dict) -> dict:
    function = definition["function"]
    return {
        "name": function["name"],
        "description": function.get("description", ""),
        "input_schema": function.get("parameters", {"type": "object", "properties": {}}),
    }


def clean_assistant_blocks(content: list) -> list:
    """只保留可以回传给 Messages API 的字段。"""
    blocks = []
    for block in content:
        if block.get("type") == "text":
            blocks.append({"type": "text", "text": block.get("text", "")})
        elif block.get("type") == "tool_use":
            blocks.append(
                {
                    "type": "tool_use",
                    "id": block["id"],
                    "name": block["name"],
                    "input": block.get("input", {}),
                }
            )
    return blocks


def generate_trajectory(seed: dict, tools_openai: list[dict], args) -> dict:
    task = seed["task"]
    tools_anthropic = [to_anthropic_tool(tool) for tool in tools_openai]
    api_messages: list[dict] = [{"role": "user", "content": task}]
    qwen_messages: list[dict] = [{"role": "user", "content": task}]
    tool_calls = 0
    final_text = ""
    endpoint = teacher_endpoint()
    headers = anthropic_headers()

    for _turn in range(args.max_turns):
        body = {
            "model": args.teacher_model,
            "max_tokens": args.max_tokens,
            "system": TEACHER_SYSTEM,
            "messages": api_messages,
        }
        if tools_anthropic:
            body["tools"] = tools_anthropic
        response = http_json(endpoint, body, headers, timeout=args.timeout)
        content = response.get("content", [])
        api_messages.append({"role": "assistant", "content": clean_assistant_blocks(content)})

        texts = [b.get("text", "") for b in content if b.get("type") == "text"]
        calls = [b for b in content if b.get("type") == "tool_use"]
        if not calls:
            final_text = "\n".join(t.strip() for t in texts if t.strip()).strip()
            if final_text:
                qwen_messages.append({"role": "assistant", "content": final_text})
            break

        qwen_calls = []
        tool_result_blocks = []
        qwen_tool_messages = []
        for call in calls:
            name = call["name"]
            arguments = call.get("input") or {}
            # 工具层面的失败（HTTP 4xx）保留为 {"error": "..."}，让模型学会处理错误；
            # 服务端故障（5xx / 网络）抛出 ToolError，整条轨迹作废。
            result = call_tool(args.api, name, arguments, timeout=args.timeout)
            tool_calls += 1
            serialized = server_tool_content(result)
            tool_result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call["id"],
                    "content": serialized,
                    **({"is_error": True} if "error" in result else {}),
                }
            )
            qwen_calls.append({"type": "function", "function": {"name": name, "arguments": arguments}})
            qwen_tool_messages.append({"role": "tool", "content": serialized})
        api_messages.append({"role": "user", "content": tool_result_blocks})
        qwen_messages.append(
            {
                "role": "assistant",
                "content": "\n".join(t.strip() for t in texts if t.strip()).strip(),
                "tool_calls": qwen_calls,
            }
        )
        qwen_messages.extend(qwen_tool_messages)

    if not final_text:
        # 循环耗尽仍未收尾（或模型给了空回答）
        return {"ok": False, "reason": "max_turns_without_answer", "tool_calls": tool_calls}

    return {
        "ok": True,
        "tool_calls": tool_calls,
        "record": {
            "task": task,
            "category": seed.get("category", "custom"),
            "teacher_model": args.teacher_model,
            "tools": tools_openai,
            "messages": qwen_messages,
        },
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="用教师模型生成工具调用 SFT 数据")
    parser.add_argument("--api", default=os.environ.get("VESPER_API", "http://127.0.0.1:8000"))
    parser.add_argument("--out", type=Path, default=Path("data/agent_tool_sft.jsonl"))
    parser.add_argument(
        "--allowed-tools",
        default=",".join(DEFAULT_TOOLS),
        help="写进轨迹的工具列表；必须与 tool_sft_train.py --allowed-tools / eval_agent.py --tools 一致",
    )
    parser.add_argument("--teacher-model", default=None)
    parser.add_argument("--num-seeds", type=int, default=300, help="程序化生成的种子数量（0 = 只用内置/文件种子）")
    parser.add_argument("--seed", type=int, default=7, help="种子生成器的随机种子（可复现）")
    parser.add_argument("--no-builtin", action="store_true", help="不使用内置种子")
    parser.add_argument("--seed-file", type=Path, default=None, help="可选：每行一个 JSON {\"task\": \"...\"} 或纯文本")
    parser.add_argument(
        "--eval-cases",
        type=Path,
        default=DEFAULT_EVAL_CASES,
        help="评测集；与其中 prompt 归一化后相同的种子会被丢弃",
    )
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--limit", type=int, default=0, help="只生成前 N 条（0 表示全部）")
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true", help="只打印种子统计，不调用任何 API")
    return parser.parse_args(argv)


def load_seed_file(path: Path) -> list[dict]:
    seeds = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            item = json.loads(line)
            seeds.append({"task": item["task"], "category": item.get("category", "custom")})
        else:
            seeds.append({"task": line, "category": "custom"})
    return seeds


def collect_seeds(args, allowed: list[str]) -> tuple[list[dict], int]:
    """Builtin + generated + file seeds, de-duplicated and eval-leak-filtered.

    Returns (seeds, number dropped because they match an eval prompt).
    """
    candidates: list[dict] = []
    if not args.no_builtin:
        candidates += [
            {"task": task, "category": category}
            for task, category in SEEDS
            if SEED_TOOLS.get(category) is None or SEED_TOOLS[category] in allowed
        ]
    if args.num_seeds > 0:
        candidates += generate_seeds(args.num_seeds, args.seed, allowed, split="train")
    if args.seed_file is not None:
        candidates += load_seed_file(args.seed_file)

    leak_filter = EvalLeakFilter(load_eval_cases(args.eval_cases)) if args.eval_cases and Path(args.eval_cases).exists() else None
    if leak_filter is None:
        print(f"warning: eval cases not found ({args.eval_cases}); leakage filter disabled")

    seeds, seen, leaked = [], set(), 0
    for seed in candidates:
        key = normalize_prompt(seed["task"])
        if key in seen:
            continue
        seen.add(key)
        if leak_filter is not None and leak_filter.leaks(seed["task"]):
            leaked += 1
            continue
        seeds.append(seed)
    return seeds, leaked


def main(argv=None) -> int:
    args = parse_args(argv)
    args.api = args.api.rstrip("/")
    allowed = [name.strip() for name in args.allowed_tools.split(",") if name.strip()]

    seeds, leaked = collect_seeds(args, allowed)
    if args.limit > 0:
        seeds = seeds[: args.limit]
    categories = Counter(seed["category"] for seed in seeds)
    print(f"seeds={len(seeds)} dropped_eval_leaks={leaked} categories={dict(sorted(categories.items()))}")
    if args.dry_run:
        for seed in seeds:
            print(f"  [{seed['category']}] {seed['task']}")
        return 0

    args.teacher_model = teacher_model(args.teacher_model)
    try:
        available = api_get(args.api, "/v1/tools")["tools"]
    except Exception as error:
        raise SystemExit(f"无法读取 Vesper 工具列表 {args.api}/v1/tools：{error}")
    tools_openai = [tool for tool in available if tool["function"]["name"] in allowed]
    missing = sorted(set(allowed) - {tool["function"]["name"] for tool in tools_openai})
    if missing:
        raise SystemExit(f"Vesper 未注册这些工具：{missing}")

    print(f"teacher={args.teacher_model} endpoint={teacher_endpoint()}")
    print(f"tools={[t['function']['name'] for t in tools_openai]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    generated = 0
    failed = 0
    total_calls = 0
    with args.out.open("w", encoding="utf-8", newline="\n") as sink:
        for index, seed in enumerate(seeds, 1):
            task = seed["task"]
            try:
                outcome = generate_trajectory(seed, tools_openai, args)
            except Exception as error:
                print(f"[{index}/{len(seeds)}] FAIL {task[:30]}…: {error}")
                failed += 1
                continue
            if not outcome["ok"]:
                print(f"[{index}/{len(seeds)}] SKIP {task[:30]}… ({outcome['reason']})")
                failed += 1
                continue
            sink.write(json.dumps(outcome["record"], ensure_ascii=False) + "\n")
            generated += 1
            total_calls += outcome["tool_calls"]
            print(f"[{index}/{len(seeds)}] OK   tool_calls={outcome['tool_calls']} {task[:36]}…")
            if args.delay > 0:
                time.sleep(args.delay)

    print(f"generated={generated} failed={failed} tool_calls={total_calls} -> {args.out}")
    print("下一步：py training/tool_sft_train.py --data", args.out)
    return 0 if generated > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

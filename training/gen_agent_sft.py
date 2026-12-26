#!/usr/bin/env python3
"""自进化流水线第 1 步：用 Claude 教师模型生成工具调用 SFT 轨迹（JSONL）。

流程：种子任务 → 调 Anthropic Messages API（教师模型，带 Vesper 的工具定义）→
教师返回 tool_use 时由本脚本通过 Vesper `POST /v1/tools/call` 真正执行工具 →
把 tool_result 回填继续，直到教师给出最终回答 → 整理成 Qwen tool-call 格式写入 JSONL。

用法：

    py training/gen_agent_sft.py --api http://127.0.0.1:8000 \
        --out data/agent_tool_sft.jsonl --allowed-tools calc,now

凭证：ANTHROPIC_API_KEY（或 ANTHROPIC_AUTH_TOKEN）；端点：ANTHROPIC_BASE_URL（可选）；
教师模型：--teacher-model、VESPER_TEACHER_MODEL、ANTHROPIC_MODEL，默认 claude-opus-5-6。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SEEDS = [
    "请使用 calc 工具计算 (12 * 7 + 5) 的值，然后告诉我结果。",
    "用 calc 工具算一下 2 ^ 3 ^ 2 等于多少。",
    "请用 calc 工具计算 (345 + 678) * 2 - 100，并给出结果。",
    "用 calc 工具计算 15 % 4 + 3 * 9 等于多少？",
    "请用 calc 工具计算 144 / 12 + 8，并给出结果。",
    "用 calc 工具计算 -3 + 10 / 4 等于多少？",
    "现在是什么时间？请用 now 工具查询后告诉我。",
    "请用 now 工具查一下当前的 Unix 时间戳和 UTC 时间。",
    "用 now 工具告诉我现在 UTC 日期是几号。",
    "请用 calc 工具计算 10 / 0，并把工具返回的结果或错误告诉用户。",
    "直接回答：中国的首都是哪里？",
    "1 + 1 等于几？直接回答，不要使用工具。",
    "用一句话解释什么是 Rust 的所有权。",
    "直接回答：HTTP 状态码 404 表示什么？",
]

TEACHER_SYSTEM = (
    "你是一个善于使用工具的助手。遇到需要计算或查询当前时间的问题时，优先调用提供的工具；"
    "如果问题不需要工具，就直接简洁回答。拿到工具结果后，根据结果用简洁的中文给出最终回答，"
    "不要编造工具结果。"
)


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
    with urllib.request.urlopen(base + path, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def api_post(base: str, path: str, payload: dict, timeout: int = 120) -> dict:
    return http_json(
        base + path,
        payload,
        {"Content-Type": "application/json"},
        timeout=timeout,
    )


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
        raise SystemExit(
            "需要 ANTHROPIC_API_KEY 或 ANTHROPIC_AUTH_TOKEN 才能调用教师模型"
        )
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
    return "claude-opus-5-6"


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


def generate_trajectory(seed: str, tools_openai: list[dict], args) -> dict:
    tools_anthropic = [to_anthropic_tool(tool) for tool in tools_openai]
    api_messages: list[dict] = [{"role": "user", "content": seed}]
    qwen_messages: list[dict] = [{"role": "user", "content": seed}]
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
        stop_reason = response.get("stop_reason")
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
            try:
                result = api_post(
                    args.api,
                    "/v1/tools/call",
                    {"name": name, "arguments": arguments},
                )["result"]
            except Exception as error:  # 工具执行失败也保留轨迹，让模型学会处理错误
                result = {"error": str(error)}
            tool_calls += 1
            tool_result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
            qwen_calls.append(
                {
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
            qwen_tool_messages.append(
                {"role": "tool", "content": json.dumps(result, ensure_ascii=False)}
            )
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
            "task": seed,
            "teacher_model": args.teacher_model,
            "tools": tools_openai,
            "messages": qwen_messages,
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description="用教师模型生成工具调用 SFT 数据")
    parser.add_argument("--api", default=os.environ.get("VESPER_API", "http://127.0.0.1:8000"))
    parser.add_argument("--out", type=Path, default=Path("data/agent_tool_sft.jsonl"))
    parser.add_argument("--allowed-tools", default="calc,now")
    parser.add_argument("--teacher-model", default=None)
    parser.add_argument("--seed-file", type=Path, default=None, help="可选：每行一个 JSON {\"task\": \"...\"} 或纯文本")
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--limit", type=int, default=0, help="只生成前 N 条（0 表示全部）")
    parser.add_argument("--delay", type=float, default=0.0)
    return parser.parse_args()


def load_seeds(path: Path | None) -> list[str]:
    if path is None:
        return list(SEEDS)
    seeds = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            seeds.append(json.loads(line)["task"])
        else:
            seeds.append(line)
    return seeds


def main() -> int:
    args = parse_args()
    args.api = args.api.rstrip("/")
    args.teacher_model = teacher_model(args.teacher_model)
    allowed = [name.strip() for name in args.allowed_tools.split(",") if name.strip()]

    try:
        available = api_get(args.api, "/v1/tools")["tools"]
    except Exception as error:
        raise SystemExit(f"无法读取 Vesper 工具列表 {args.api}/v1/tools：{error}")
    tools_openai = [
        tool
        for tool in available
        if tool["function"]["name"] in allowed
    ]
    missing = sorted(set(allowed) - {tool["function"]["name"] for tool in tools_openai})
    if missing:
        raise SystemExit(f"Vesper 未注册这些工具：{missing}")

    seeds = load_seeds(args.seed_file)
    if args.limit > 0:
        seeds = seeds[: args.limit]

    print(f"teacher={args.teacher_model} endpoint={teacher_endpoint()}")
    print(f"tools={[t['function']['name'] for t in tools_openai]} seeds={len(seeds)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    generated = 0
    failed = 0
    total_calls = 0
    with args.out.open("w", encoding="utf-8", newline="\n") as sink:
        for index, seed in enumerate(seeds, 1):
            try:
                outcome = generate_trajectory(seed, tools_openai, args)
            except Exception as error:
                print(f"[{index}/{len(seeds)}] FAIL {seed[:30]}…: {error}")
                failed += 1
                continue
            if not outcome["ok"]:
                print(f"[{index}/{len(seeds)}] SKIP {seed[:30]}… ({outcome['reason']})")
                failed += 1
                continue
            sink.write(json.dumps(outcome["record"], ensure_ascii=False) + "\n")
            generated += 1
            total_calls += outcome["tool_calls"]
            print(
                f"[{index}/{len(seeds)}] OK   tool_calls={outcome['tool_calls']} "
                f"{seed[:36]}…"
            )
            if args.delay > 0:
                time.sleep(args.delay)

    print(f"generated={generated} failed={failed} tool_calls={total_calls} -> {args.out}")
    print("下一步：py training/tool_sft_train.py --data", args.out)
    return 0 if generated > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

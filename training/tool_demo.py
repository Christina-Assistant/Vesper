"""
tool_demo.py - 验证 Vesper API 的工具调用（需要先启动 cargo run --bin vesper-api）

演示 4 件事：
  1. GET  /v1/tools               列出当前注册的本地工具
  2. POST /v1/chat/completions    OpenAI 风格：模型返回 tool_calls → 客户端执行 → 第二轮回答
  3. POST /v1/messages            Anthropic 风格（Claude Code 协议）：返回 tool_use 块
  4. POST /v1/agent               服务端自动执行工具并提供最终回答

用法：
  python training/tool_demo.py
  python training/tool_demo.py --base-url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import ast
import json
import operator
import os
import sys
import urllib.error
import urllib.request

CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "calc",
        "description": "Evaluate a basic arithmetic expression (+, -, *, /, %, ^, parentheses).",
        "parameters": {
            "type": "object",
            "properties": {
                "expr": {"type": "string", "description": "Arithmetic expression, e.g. (12 * 7) + 5"}
            },
            "required": ["expr"],
            "additionalProperties": False,
        },
    },
}

CALC_TOOL_ANTHROPIC = {
    "name": "calc",
    "description": "Evaluate a basic arithmetic expression (+, -, *, /, %, ^, parentheses).",
    "input_schema": CALC_TOOL["function"]["parameters"],
}


def api_headers() -> dict:
    """JSON headers; adds the bearer token when VESPER_API_TOKEN is set."""
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("VESPER_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def post_json(base_url: str, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=api_headers(),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} {path}: {body}") from error


def get_json(base_url: str, path: str) -> dict:
    request = urllib.request.Request(base_url.rstrip("/") + path, headers=api_headers())
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def safe_calc(expr: str) -> float:
    """演示用本地计算（AST 白名单，不使用 eval）。"""
    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError("unsupported expression")

    return evaluate(ast.parse(expr, mode="eval"))


def demo_tools(base_url: str) -> None:
    print("\n=== 1. GET /v1/tools ===")
    tools = get_json(base_url, "/v1/tools")["tools"]
    print("registered tools:", [tool["function"]["name"] for tool in tools])


def demo_openai(base_url: str) -> None:
    print("\n=== 2. OpenAI /v1/chat/completions（客户端执行工具）===")
    messages = [
        {"role": "system", "content": "你是 Vesper，一个严谨的助手。"},
        {"role": "user", "content": "请用工具计算 12 乘以 7 再加 5 等于多少？"},
    ]
    first = post_json(
        base_url,
        "/v1/chat/completions",
        {
            "messages": messages,
            "tools": [CALC_TOOL],
            "max_tokens": 160,
            "temperature": 0.0,
        },
    )
    choice = first["choices"][0]
    print("finish_reason:", choice["finish_reason"])
    print("first message:", json.dumps(choice["message"], ensure_ascii=False))
    tool_calls = choice["message"].get("tool_calls") or []
    if not tool_calls:
        print("模型这次没有调用工具，输出文本：", choice["message"].get("content"))
        return

    messages.append(choice["message"])
    for call in tool_calls:
        arguments = json.loads(call["function"]["arguments"] or "{}")
        if call["function"]["name"] == "calc":
            result = {"expr": arguments.get("expr"), "value": safe_calc(arguments["expr"])}
        else:
            result = {"error": f"unsupported tool: {call['function']['name']}"}
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            }
        )
    second = post_json(
        base_url,
        "/v1/chat/completions",
        {
            "messages": messages,
            "tools": [CALC_TOOL],
            "max_tokens": 160,
            "temperature": 0.3,
        },
    )
    answer = second["choices"][0]["message"].get("content", "")
    print("final answer:", answer)


def demo_anthropic(base_url: str) -> None:
    print("\n=== 3. Anthropic /v1/messages（tool_use 块）===")
    response = post_json(
        base_url,
        "/v1/messages",
        {
            "model": "vesper",
            "max_tokens": 160,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "12 乘以 7 再加 5 等于多少？"}],
            "tools": [CALC_TOOL_ANTHROPIC],
        },
    )
    print("stop_reason:", response.get("stop_reason"))
    print("content:", json.dumps(response.get("content"), ensure_ascii=False))


def demo_agent(base_url: str) -> None:
    print("\n=== 4. /v1/agent（服务端自动执行工具）===")
    response = post_json(
        base_url,
        "/v1/agent",
        {
            "messages": [
                {"role": "system", "content": "你是 Vesper，一个严谨的助手。"},
                {"role": "user", "content": "请用工具计算 12 乘以 7 再加 5 等于多少？"},
            ],
            "tools": ["calc"],
            "max_tokens": 160,
            "temperature": 0.2,
            "max_steps": 3,
        },
    )
    print("stop_reason:", response.get("stop_reason"))
    for index, step in enumerate(response.get("steps", []), 1):
        print(f"step {index}: {step['tool']}({json.dumps(step['arguments'], ensure_ascii=False)}) -> {json.dumps(step['result'], ensure_ascii=False)}")
    print("final content:", response.get("content"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Vesper tool-calling demo")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    try:
        health = get_json(args.base_url, "/health")
    except Exception as error:  # noqa: BLE001
        print(f"无法连接 {args.base_url}：{error}")
        print("请先在另一个终端启动：cargo run --bin vesper-api")
        return 1
    print("health:", health)

    try:
        demo_tools(args.base_url)
        demo_openai(args.base_url)
        demo_anthropic(args.base_url)
        demo_agent(args.base_url)
    except Exception as error:  # noqa: BLE001
        print("demo failed:", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

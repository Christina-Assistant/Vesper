#!/usr/bin/env python3
"""call_agent 能力演示：本地 1.5B 模型 vs 本地 + Claude 子 agent。

用法（先启动 Vesper API，并配置好 ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL）：

    py training/call_agent_demo.py

依次展示：
  1. GET  /v1/tools              —— call_agent 已注册
  2. POST /v1/tools/call         —— 直接调用 call_agent 解决本地模型会做错的难题
  3. POST /v1/chat/completions   —— 纯本地 1.5B 的基线答案（允许前导零，错误）
  4. POST /v1/agent              —— 本地模型自己发工具调用、Vesper 代为执行并回填结果
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("VESPER_API", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 180

TASK = (
    "写一个正则表达式，精确匹配合法的 IPv4 地址：四段 0-255 的数字，不允许前导零（0 本身可以），"
    "用 ^ 和 $ 锚定。只输出正则和 3 行简短说明。"
)

VALID = ["0.0.0.0", "9.9.9.9", "10.0.0.1", "192.168.1.1", "172.16.254.1", "255.255.255.255"]
INVALID = [
    "",
    "1.2.3",
    "1.2.3.4.5",
    "256.1.1.1",
    "1.2.3.256",
    "01.2.3.4",
    "1.2.3.04",
    "1.2.3.4.",
    "a.b.c.d",
    "1.2.3.4 ",
]


def api_headers() -> dict:
    """JSON headers; adds the bearer token when VESPER_API_TOKEN is set."""
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("VESPER_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def api(method: str, path: str, payload: dict | None = None) -> dict:
    data = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    request = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers=api_headers(),
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        raise SystemExit(f"{method} {path} -> HTTP {error.code}: {body[:500]}")


def extract_regex(text: str) -> str | None:
    """从回答里找出 ^...$ 形式的正则（去掉 Markdown 围栏/列表符号）。"""
    for line in text.splitlines():
        cleaned = line.strip()
        cleaned = re.sub(r"^[-*+]\s+", "", cleaned)
        cleaned = cleaned.strip("`").strip()
        if cleaned.startswith("^") and cleaned.endswith("$") and "\\." in cleaned:
            return cleaned
    match = re.search(r"\^[^\n]*?\$", text)
    return match.group(0) if match else None


def grade(pattern: str | None) -> tuple[int, int, list[str]]:
    """返回 (通过数, 总数, 失败用例描述)。"""
    if not pattern:
        return 0, len(VALID) + len(INVALID), ["没有找到正则表达式"]
    try:
        compiled = re.compile(pattern)
    except re.error as error:
        return 0, len(VALID) + len(INVALID), [f"正则无法编译: {error}"]
    failures: list[str] = []
    passed = 0
    for sample in VALID:
        if compiled.fullmatch(sample):
            passed += 1
        else:
            failures.append(f"应匹配但没匹配: {sample!r}")
    for sample in INVALID:
        if compiled.fullmatch(sample):
            failures.append(f"不应匹配却匹配了: {sample!r}")
        else:
            passed += 1
    return passed, len(VALID) + len(INVALID), failures


def banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> int:
    banner("0. 健康检查")
    health = api("GET", "/health")
    print("GET /health ->", health)

    banner("1. GET /v1/tools：call_agent 已注册")
    tools = api("GET", "/v1/tools")["tools"]
    names = [tool["function"]["name"] for tool in tools]
    print("可用工具:", names)
    call_agent = next(t for t in tools if t["function"]["name"] == "call_agent")
    print("call_agent 参数:", json.dumps(call_agent["function"]["parameters"], ensure_ascii=False))

    banner("2. POST /v1/tools/call：直接让 call_agent 子 agent 解题")
    started = time.time()
    direct = api(
        "POST",
        "/v1/tools/call",
        {"name": "call_agent", "arguments": {"prompt": TASK}},
    )
    elapsed = time.time() - started
    result = direct["result"]
    print(f"task: {TASK}")
    print(f"agent={result.get('agent')}  model={result.get('model')}  "
          f"stop_reason={result.get('stop_reason')}  耗时={elapsed:.2f}s")
    print("--- 子 agent 回答 ---")
    print(result.get("text", "")[:1500])
    sub_pattern = extract_regex(result.get("text", ""))
    sub_passed, total, sub_failures = grade(sub_pattern)
    print(f"\n提取到的正则: {sub_pattern}")
    print(f"用例通过: {sub_passed}/{total}")
    for failure in sub_failures:
        print("  ✗", failure)
    if not sub_failures:
        print("  ✓ 全部合法/非法 IPv4 用例判定正确（含 01.2.3.4、1.2.3.04 等前导零拒绝）")

    banner("3. 对照基线：纯本地 1.5B（/v1/chat/completions）回答同一道题")
    started = time.time()
    local = api(
        "POST",
        "/v1/chat/completions",
        {
            "model": "vesper",
            "messages": [{"role": "user", "content": TASK}],
            "max_tokens": 300,
            "temperature": 0,
        },
    )
    local_text = local["choices"][0]["message"]["content"]
    local_elapsed = time.time() - started
    print(f"耗时={local_elapsed:.2f}s")
    print("--- 本地模型回答 ---")
    print(local_text[:1200])
    local_pattern = extract_regex(local_text)
    local_passed, _, local_failures = grade(local_pattern)
    print(f"\n提取到的正则: {local_pattern}")
    print(f"用例通过: {local_passed}/{total}")
    for failure in local_failures:
        print("  ✗", failure)

    banner("4. POST /v1/agent：本地模型自己决定调用 call_agent")
    started = time.time()
    agent = api(
        "POST",
        "/v1/agent",
        {
            "messages": [
                {
                    "role": "user",
                    "content": "请调用 call_agent 工具，让它用一句话解释 Rust 的所有权规则。",
                }
            ],
            "tools": ["call_agent"],
            "max_steps": 3,
            "max_tokens": 220,
            "temperature": 0,
        },
    )
    agent_elapsed = time.time() - started
    steps = agent.get("steps") or []
    print(f"stop_reason={agent.get('stop_reason')}  步数={len(steps)}  耗时={agent_elapsed:.2f}s")
    for index, step in enumerate(steps, 1):
        arguments = json.dumps(step.get("arguments"), ensure_ascii=False)
        tool_result = step.get("result", {})
        print(f"  step {index}: tool={step.get('tool')}  arguments={arguments[:160]}")
        print(f"          -> model={tool_result.get('model')}  "
              f"stop_reason={tool_result.get('stop_reason')}")
        print(f"          -> text={str(tool_result.get('text', ''))[:300]}")
    print("--- 本地模型最终输出（1.5B 的收尾质量有限，仅作展示） ---")
    print((agent.get("content") or "").strip()[:500] or "(空)")

    banner("结论")
    print(f"纯本地 1.5B 正则用例:           {local_passed}/{total}")
    print(f"本地 + call_agent 子 agent:     {sub_passed}/{total}")
    print(f"/v1/agent 循环实际调用 call_agent: {len(steps)} 次")
    ok = sub_passed == total and any(s.get("tool") == "call_agent" for s in steps)
    print("✅ 演示成功" if ok else "⚠️ 部分环节未达预期，请看上面输出")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

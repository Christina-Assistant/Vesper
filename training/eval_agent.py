#!/usr/bin/env python3
"""自进化流水线第 3 步：评测 Vesper 本地模型的工具调用能力。

对 Vesper API 的 `POST /v1/agent`（本地模型 + 工具循环）跑一组固定用例：
每题检查「是否按预期用了工具」和「最终回答是否正确」，统计通过率、空回答率、
重复调用次数与延迟。用来对比微调前后的 adapter：

    # 基线（当前 adapter）
    py training/eval_agent.py --label baseline --out data/eval_baseline.json
    # 换 adapter 重启 API 后再测
    py training/eval_agent.py --label tool-sft --out data/eval_tool_sft.json \
        --baseline data/eval_baseline.json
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


def _calc_value(steps: list[dict], expected: float) -> bool:
    for step in steps:
        if step.get("tool") != "calc":
            continue
        result = step.get("result") or {}
        value = result.get("value")
        if isinstance(value, (int, float)) and abs(float(value) - expected) < 1e-6:
            return True
    return False


def _number_answer(expected: str):
    def check(steps: list[dict], content: str) -> bool:
        return expected in content.replace(",", "")

    return check


def _make_calc_check(expected: float) -> "callable":
    text = str(int(expected)) if float(expected).is_integer() else str(expected)

    def check(steps: list[dict], content: str) -> bool:
        if _calc_value(steps, expected):
            return True
        return text in content.replace(",", "")

    return check


def _check_now(steps: list[dict], content: str) -> bool:
    for step in steps:
        if step.get("tool") == "now":
            result = step.get("result") or {}
            if result.get("utc") and result.get("unix") is not None:
                return True
    return bool(content.strip()) and ":" in content


def _check_contains(needles: tuple[str, ...]):
    def check(steps: list[dict], content: str) -> bool:
        return any(needle in content for needle in needles)

    return check


def _check_call_agent_result(needles: tuple[str, ...]):
    def check(steps: list[dict], content: str) -> bool:
        texts = []
        for step in steps:
            if step.get("tool") == "call_agent":
                result = step.get("result") or {}
                if isinstance(result.get("text"), str):
                    texts.append(result["text"])
        joined = "\n".join(texts + [content])
        return any(needle in joined for needle in needles) and bool(content.strip())

    return check


CASES = [
    {
        "id": "calc_basic",
        "prompt": "请使用 calc 工具计算 (12 * 7 + 5) 的值，然后告诉我结果。",
        "expect_tools": ["calc"],
        "check": _make_calc_check(89),
    },
    {
        "id": "calc_power",
        "prompt": "用 calc 工具算一下 2 ^ 3 ^ 2 等于多少。",
        "expect_tools": ["calc"],
        "check": _make_calc_check(512),
    },
    {
        "id": "calc_mixed",
        "prompt": "请用 calc 工具计算 (345 + 678) * 2 - 100，并给出结果。",
        "expect_tools": ["calc"],
        "check": _make_calc_check(1946),
    },
    {
        "id": "calc_percent",
        "prompt": "用 calc 工具计算 15 % 4 + 3 * 9 等于多少？",
        "expect_tools": ["calc"],
        "check": _make_calc_check(30),
    },
    {
        "id": "now_utc",
        "prompt": "现在是什么时间？请用 now 工具查询后告诉我。",
        "expect_tools": ["now"],
        "check": _check_now,
    },
    {
        "id": "no_tool_capital",
        "prompt": "直接回答：中国的首都是哪里？",
        "expect_tools": [],
        "check": _check_contains(("北京",)),
    },
    {
        "id": "no_tool_math",
        "prompt": "直接回答：1 + 1 等于几？",
        "expect_tools": [],
        "check": _number_answer("2"),
    },
    {
        "id": "call_agent_translate",
        "prompt": "请调用 call_agent 工具，让它把 'Good morning' 翻译成中文，并把翻译结果告诉我。",
        "expect_tools": ["call_agent"],
        "check": _check_call_agent_result(("早上好", "早安", "上午好")),
    },
    {
        "id": "call_agent_explain",
        "prompt": "请调用 call_agent 工具，让它用一句话解释什么是 HTTP 协议，并把结果告诉我。",
        "expect_tools": ["call_agent"],
        "check": _check_call_agent_result(("HTTP",)),
    },
]


def api_post(base: str, path: str, payload: dict, timeout: int = 180) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base + path,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def run_case(base: str, case: dict, max_steps: int, max_tokens: int) -> dict:
    started = time.time()
    error = None
    data: dict = {}
    try:
        data = api_post(
            base,
            "/v1/agent",
            {
                "messages": [{"role": "user", "content": case["prompt"]}],
                "max_steps": max_steps,
                "max_tokens": max_tokens,
                "temperature": 0,
            },
        )
    except Exception as exc:  # noqa: BLE001 - report every failure as a failed case
        error = str(exc)
    latency_ms = int((time.time() - started) * 1000)

    steps = data.get("steps") or []
    content = (data.get("content") or "").strip()
    tool_names = [step.get("tool") for step in steps]
    expected = case["expect_tools"]
    if expected:
        tools_ok = all(name in tool_names for name in expected)
    else:
        tools_ok = not steps
    answer_ok = False if error else bool(case["check"](steps, content))

    call_keys = [
        (step.get("tool"), json.dumps(step.get("arguments") or {}, sort_keys=True, ensure_ascii=False))
        for step in steps
    ]
    duplicate_calls = len(call_keys) - len(set(call_keys))

    return {
        "id": case["id"],
        "tools_ok": tools_ok,
        "answer_ok": answer_ok,
        "passed": bool(tools_ok and answer_ok and not error),
        "tool_names": tool_names,
        "expected_tools": expected,
        "calls": len(steps),
        "duplicate_calls": duplicate_calls,
        "empty_final": not bool(content),
        "latency_ms": latency_ms,
        "stop_reason": data.get("stop_reason"),
        "error": error,
        "final_preview": content[:160],
    }


def summarize(results: list[dict]) -> dict:
    total = len(results)
    return {
        "total": total,
        "passed": sum(1 for r in results if r["passed"]),
        "tools_ok": sum(1 for r in results if r["tools_ok"]),
        "answer_ok": sum(1 for r in results if r["answer_ok"]),
        "empty_final": sum(1 for r in results if r["empty_final"]),
        "total_calls": sum(r["calls"] for r in results),
        "duplicate_calls": sum(r["duplicate_calls"] for r in results),
        "errors": sum(1 for r in results if r["error"]),
        "avg_latency_ms": int(sum(r["latency_ms"] for r in results) / max(1, total)),
    }


def print_table(label: str, results: list[dict]) -> None:
    print(f"\n=== {label} ===")
    header = f"{'case':<24}{'tools':<7}{'answer':<8}{'pass':<6}{'calls':<7}{'dup':<5}{'empty':<7}{'ms':>6}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['id']:<24}{'OK' if r['tools_ok'] else 'FAIL':<7}"
            f"{'OK' if r['answer_ok'] else 'FAIL':<8}"
            f"{'PASS' if r['passed'] else 'FAIL':<6}"
            f"{r['calls']:<7}{r['duplicate_calls']:<5}"
            f"{'yes' if r['empty_final'] else 'no':<7}{r['latency_ms']:>6}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="评测 Vesper 本地模型的工具调用能力")
    parser.add_argument("--api", default=os.environ.get("VESPER_API", "http://127.0.0.1:8000"))
    parser.add_argument("--label", default="current")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--only", default="", help="只跑这些用例，逗号分隔")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base = args.api.rstrip("/")
    cases = CASES
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        cases = [case for case in CASES if case["id"] in wanted]
        if not cases:
            raise SystemExit(f"--only 没有匹配到用例：{args.only}")

    results = []
    for case in cases:
        result = run_case(base, case, args.max_steps, args.max_tokens)
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['id']}  tools={result['tool_names']}  "
              f"empty_final={result['empty_final']}  dup={result['duplicate_calls']}")
    summary = summarize(results)
    print_table(args.label, results)

    print(
        f"\nsummary[{args.label}]: passed={summary['passed']}/{summary['total']} "
        f"tools_ok={summary['tools_ok']}/{summary['total']} "
        f"answer_ok={summary['answer_ok']}/{summary['total']} "
        f"empty_final={summary['empty_final']}/{summary['total']} "
        f"calls={summary['total_calls']} duplicate_calls={summary['duplicate_calls']} "
        f"avg_latency_ms={summary['avg_latency_ms']}"
    )

    if args.baseline is not None and args.baseline.exists():
        old = json.loads(args.baseline.read_text(encoding="utf-8"))
        old_summary = old.get("summary", {})
        print(f"\n=== 对比 {old.get('label', 'baseline')} -> {args.label} ===")
        for key in ("passed", "tools_ok", "answer_ok", "empty_final", "duplicate_calls"):
            before = old_summary.get(key, 0)
            after = summary[key]
            delta = after - before
            print(f"{key:<16} {before:>4} -> {after:<4} ({delta:+d})")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "label": args.label,
                    "api": base,
                    "timestamp": int(time.time()),
                    "summary": summary,
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"saved={args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

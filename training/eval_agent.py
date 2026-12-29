#!/usr/bin/env python3
"""自进化流水线第 3 步：评测 Vesper 本地模型的工具调用能力。

对 Vesper API 的 `POST /v1/agent`（本地模型 + 工具循环）跑 data/eval_cases.jsonl
里的留出用例（9 个历史用例 + 程序生成的用例，训练种子不会与其重合）。每题分别判定：

- tools_ok：是否按预期用了工具（无需工具的题必须一次都不调用）；
- tool_result_ok：工具本身是否返回了正确结果（仅供参考，不计入 passed）；
- answer_ok：**最终回答文本**是否正确（数字按边界匹配、时间按格式匹配……）；
- passed = tools_ok and answer_ok。

请求里显式带上 `tools` 列表（默认 calc,now,call_agent，与训练一致）。
`--repeats N` 每题跑 N 次，报告通过率和 95% 置信区间（temperature>0 时有意义）。

    # 基线（当前 adapter）
    py training/eval_agent.py --label baseline --out data/eval_baseline.json
    # 换 adapter 重启 API 后再测
    py training/eval_agent.py --label tool-sft --out data/eval_tool_sft.json \
        --baseline data/eval_baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_tasks import DEFAULT_EVAL_CASES, load_eval_cases, score_answer, score_tool_result  # noqa: E402
from chat_format import DEFAULT_TOOLS, vesper_api_headers  # noqa: E402


def api_post(base: str, path: str, payload: dict, timeout: int = 180) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base + path,
        data=data,
        method="POST",
        headers=vesper_api_headers(),
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {error.code}: {body[:300]}") from None


def agent_request(case: dict, tools: list[str], args) -> dict:
    return {
        "messages": [{"role": "user", "content": case["prompt"]}],
        "max_steps": args.max_steps,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "tools": list(tools),
    }


def score_run(case: dict, data: dict, error: str | None) -> dict:
    """Score one /v1/agent response (pure; unit-tested)."""
    steps = data.get("steps") or []
    content = (data.get("content") or "").strip()
    tool_names = [step.get("tool") for step in steps]
    expected = case["expect_tools"]
    if expected:
        tools_ok = set(expected) <= set(tool_names)
    else:
        tools_ok = not steps
    answer_ok = False if error else score_answer(case["check"], content, case["prompt"])
    tool_result_ok = None if error else score_tool_result(case["check"], steps)

    call_keys = [
        (step.get("tool"), json.dumps(step.get("arguments") or {}, sort_keys=True, ensure_ascii=False))
        for step in steps
    ]
    return {
        "tools_ok": tools_ok,
        "answer_ok": answer_ok,
        "tool_result_ok": tool_result_ok,
        "passed": bool(tools_ok and answer_ok and not error),
        "tool_names": tool_names,
        "steps": [
            {"tool": step.get("tool"), "arguments": step.get("arguments"), "result": step.get("result")}
            for step in steps
        ],
        "calls": len(steps),
        "duplicate_calls": len(call_keys) - len(set(call_keys)),
        "empty_final": not bool(content),
        "stop_reason": data.get("stop_reason"),
        "error": error,
        "final_preview": content[:200],
    }


def run_case(base: str, case: dict, tools: list[str], args) -> dict:
    started = time.time()
    error = None
    data: dict = {}
    try:
        data = api_post(base, "/v1/agent", agent_request(case, tools, args), timeout=args.timeout)
    except Exception as exc:  # noqa: BLE001 - report every failure as a failed case
        error = str(exc)
    scored = score_run(case, data, error)
    scored["latency_ms"] = int((time.time() - started) * 1000)
    return scored


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def aggregate_case(case: dict, runs: list[dict]) -> dict:
    """Collapse N runs of one case into a result row (old keys kept; booleans = majority)."""
    n = len(runs)
    passes = sum(1 for run in runs if run["passed"])
    first = runs[0]
    majority = lambda key: sum(1 for run in runs if run[key]) * 2 > n  # noqa: E731
    tool_results = [run["tool_result_ok"] for run in runs if run["tool_result_ok"] is not None]
    return {
        "id": case["id"],
        "category": case.get("category", "uncategorized"),
        "prompt": case["prompt"],
        "tools_ok": majority("tools_ok"),
        "answer_ok": majority("answer_ok"),
        "passed": majority("passed"),
        "pass_rate": passes / n,
        "tool_result_ok": (sum(tool_results) * 2 > len(tool_results)) if tool_results else None,
        "tool_names": first["tool_names"],
        "expected_tools": case["expect_tools"],
        "calls": round(sum(run["calls"] for run in runs) / n, 2),
        "duplicate_calls": round(sum(run["duplicate_calls"] for run in runs) / n, 2),
        "empty_final": majority("empty_final"),
        "latency_ms": int(sum(run["latency_ms"] for run in runs) / n),
        "stop_reason": first["stop_reason"],
        "error": next((run["error"] for run in runs if run["error"]), None),
        "final_preview": first["final_preview"],
        "runs": runs,
    }


def summarize(results: list[dict]) -> dict:
    total = len(results)
    run_total = sum(len(r["runs"]) for r in results)
    run_passes = sum(sum(1 for run in r["runs"] if run["passed"]) for r in results)
    low, high = wilson_interval(run_passes, run_total)
    by_category: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_category[r["category"]].append(r)
    return {
        # legacy keys (counts over cases)
        "total": total,
        "passed": sum(1 for r in results if r["passed"]),
        "tools_ok": sum(1 for r in results if r["tools_ok"]),
        "answer_ok": sum(1 for r in results if r["answer_ok"]),
        "empty_final": sum(1 for r in results if r["empty_final"]),
        "total_calls": round(sum(r["calls"] for r in results), 2),
        "duplicate_calls": round(sum(r["duplicate_calls"] for r in results), 2),
        "errors": sum(1 for r in results if r["error"]),
        "avg_latency_ms": int(sum(r["latency_ms"] for r in results) / max(1, total)),
        # rates over all runs
        "runs": run_total,
        "pass_rate": run_passes / run_total if run_total else 0.0,
        "pass_rate_ci95": [round(low, 4), round(high, 4)],
        "tool_result_ok": sum(1 for r in results if r["tool_result_ok"]),
        "by_category": {
            name: {
                "cases": len(rows),
                "pass_rate": round(sum(r["pass_rate"] for r in rows) / len(rows), 4),
                "tools_ok": sum(1 for r in rows if r["tools_ok"]),
                "answer_ok": sum(1 for r in rows if r["answer_ok"]),
            }
            for name, rows in sorted(by_category.items())
        },
    }


def print_table(label: str, results: list[dict]) -> None:
    print(f"\n=== {label} ===")
    header = f"{'case':<26}{'tools':<7}{'answer':<8}{'toolres':<9}{'rate':<7}{'calls':<7}{'dup':<6}{'empty':<7}{'ms':>7}"
    print(header)
    print("-" * len(header))
    for r in results:
        toolres = "-" if r["tool_result_ok"] is None else ("OK" if r["tool_result_ok"] else "FAIL")
        print(
            f"{r['id']:<26}{'OK' if r['tools_ok'] else 'FAIL':<7}"
            f"{'OK' if r['answer_ok'] else 'FAIL':<8}{toolres:<9}"
            f"{r['pass_rate']:<7.2f}{r['calls']:<7}{r['duplicate_calls']:<6}"
            f"{'yes' if r['empty_final'] else 'no':<7}{r['latency_ms']:>7}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="评测 Vesper 本地模型的工具调用能力")
    parser.add_argument("--api", default=os.environ.get("VESPER_API", "http://127.0.0.1:8000"))
    parser.add_argument("--cases", type=Path, default=DEFAULT_EVAL_CASES)
    parser.add_argument("--label", default="current")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument(
        "--tools",
        default=",".join(DEFAULT_TOOLS),
        help="发给 /v1/agent 的工具列表，需与训练时 --allowed-tools 一致；需要其他工具的用例会被跳过",
    )
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=1, help="每个用例重复次数（建议 temperature>0 时使用）")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--only", default="", help="只跑这些用例 id 或类别，逗号分隔")
    return parser.parse_args(argv)


def select_cases(cases: list[dict], tools: list[str], only: str) -> tuple[list[dict], list[str]]:
    skipped = [case["id"] for case in cases if not set(case["expect_tools"]) <= set(tools)]
    selected = [case for case in cases if case["id"] not in skipped]
    if only:
        wanted = {name.strip() for name in only.split(",") if name.strip()}
        selected = [case for case in selected if case["id"] in wanted or case.get("category") in wanted]
    return selected, skipped


def main(argv=None) -> int:
    args = parse_args(argv)
    base = args.api.rstrip("/")
    tools = [name.strip() for name in args.tools.split(",") if name.strip()]
    cases, skipped = select_cases(load_eval_cases(args.cases), tools, args.only)
    if skipped:
        print(f"skipped {len(skipped)} cases needing tools outside {tools}")
    if not cases:
        raise SystemExit(f"没有可运行的用例（--only={args.only!r} --tools={args.tools!r}）")
    repeats = max(1, args.repeats)

    results = []
    for case in cases:
        runs = [run_case(base, case, tools, args) for _ in range(repeats)]
        result = aggregate_case(case, runs)
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        args_preview = "; ".join(
            f"{step['tool']}({json.dumps(step['arguments'], ensure_ascii=False)})"
            f"={json.dumps(step['result'], ensure_ascii=False)[:80]}"
            for step in runs[0]["steps"]
        )
        print(
            f"[{status}] {result['id']} rate={result['pass_rate']:.2f} tools_ok={result['tools_ok']} "
            f"answer_ok={result['answer_ok']} steps=[{args_preview}] final={result['final_preview'][:60]!r}"
        )
    summary = summarize(results)
    print_table(args.label, results)

    low, high = summary["pass_rate_ci95"]
    print(
        f"\nsummary[{args.label}]: passed={summary['passed']}/{summary['total']} "
        f"tools_ok={summary['tools_ok']}/{summary['total']} "
        f"answer_ok={summary['answer_ok']}/{summary['total']} "
        f"empty_final={summary['empty_final']}/{summary['total']} "
        f"calls={summary['total_calls']} duplicate_calls={summary['duplicate_calls']} "
        f"avg_latency_ms={summary['avg_latency_ms']}"
    )
    print(
        f"pass_rate={summary['pass_rate']:.3f} (95% CI {low:.3f}-{high:.3f}, runs={summary['runs']})"
    )
    for name, row in summary["by_category"].items():
        print(f"  {name:<16} cases={row['cases']:<4} pass_rate={row['pass_rate']:.2f}")

    if args.baseline is not None and args.baseline.exists():
        old = json.loads(args.baseline.read_text(encoding="utf-8"))
        old_summary = old.get("summary", {})
        print(f"\n=== 对比 {old.get('label', 'baseline')} -> {args.label} ===")
        if old_summary.get("total") != summary["total"]:
            print(f"note: case count differs ({old_summary.get('total')} -> {summary['total']}); compare pass_rate")
        for key in ("passed", "tools_ok", "answer_ok", "empty_final", "duplicate_calls"):
            before = old_summary.get(key, 0)
            after = summary[key]
            print(f"{key:<16} {before:>6} -> {after:<6} ({after - before:+g})")
        if "pass_rate" in old_summary:
            print(f"{'pass_rate':<16} {old_summary['pass_rate']:>6.3f} -> {summary['pass_rate']:<6.3f} "
                  f"({summary['pass_rate'] - old_summary['pass_rate']:+.3f})")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "label": args.label,
                    "api": base,
                    "timestamp": int(time.time()),
                    "tools": tools,
                    "repeats": repeats,
                    "temperature": args.temperature,
                    "cases_file": str(args.cases),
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

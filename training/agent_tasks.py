"""Task pools, seed generation, eval cases and answer scoring for the tool-calling
self-evolution pipeline (gen_agent_sft.py -> tool_sft_train.py -> eval_agent.py).

Pure standard library. Two invariants matter:

1. Evaluation prompts never appear in training data. Static pools are partitioned
   into train / eval halves, and `gen_agent_sft.py` drops any seed whose
   normalized text matches an eval prompt (`EvalLeakFilter`).
2. Arithmetic expectations are computed with the same semantics as the Rust
   `calc` tool (src/tools.rs): `^` is right-associative and binds tighter than
   unary minus on its left operand; `%` is a truncated (fmod) remainder; `/` is
   float division.

Regenerate the eval set (only when you intentionally change it, since it resets
comparability with older eval results):

    python training/agent_tasks.py --write-eval data/eval_cases.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import unicodedata
from pathlib import Path

DEFAULT_EVAL_CASES = Path(__file__).resolve().parent.parent / "data" / "eval_cases.jsonl"
EVAL_SEED = 20261229


# ---------------------------------------------------------------------------
# calc semantics (mirror of src/tools.rs ExpressionParser)
# ---------------------------------------------------------------------------


class CalcError(ValueError):
    pass


def calc(expr: str) -> float:
    tokens = re.findall(r"\d+(?:\.\d+)?|[-+*/%^()]", expr.replace(" ", ""))
    if "".join(tokens) != expr.replace(" ", ""):
        raise CalcError(f"unsupported characters in {expr!r}")
    position = 0

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    def parse_expr():
        value = parse_term()
        while peek() in ("+", "-"):
            value = value + parse_term() if take() == "+" else value - parse_term()
        return value

    def parse_term():
        value = parse_unary()
        while peek() in ("*", "/", "%"):
            op = take()
            right = parse_unary()
            if op == "*":
                value *= right
            else:
                if right == 0:
                    raise CalcError("division by zero")
                value = value / right if op == "/" else math.fmod(value, right)
        return value

    def parse_unary():
        if peek() == "-":
            take()
            return -parse_unary()
        if peek() == "+":
            take()
            return parse_unary()
        return parse_power()

    def parse_power():
        base = parse_primary()
        if peek() == "^":
            take()
            return math.pow(base, parse_unary())
        return base

    def parse_primary():
        token = peek()
        if token == "(":
            take()
            value = parse_expr()
            if take() != ")":
                raise CalcError("expected )")
            return value
        if token is None or not re.fullmatch(r"\d+(?:\.\d+)?", token):
            raise CalcError(f"unexpected token {token!r}")
        take()
        return float(token)

    value = parse_expr()
    if position != len(tokens):
        raise CalcError("trailing input")
    return value


def format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6g}"


# ---------------------------------------------------------------------------
# Prompt pools. Every static pool is split: index % 4 == 0 -> eval, else train.
# ---------------------------------------------------------------------------

CALC_TEMPLATES_EXPLICIT = [
    "请使用 calc 工具计算 {expr} 的值，然后告诉我结果。",
    "用 calc 工具算一下 {expr} 等于多少。",
    "请用 calc 工具计算 {expr}，并给出结果。",
    "Use the calc tool to compute {expr} and tell me the result.",
    "帮我用计算工具算 {expr}。",
    "calc: {expr} = ?",
]
CALC_TEMPLATES_IMPLICIT = [
    "{expr} 等于多少？",
    "算一下 {expr}。",
    "What is {expr}?",
    "请精确计算 {expr} 的结果。",
]
PERCENT_TEMPLATES = [
    "{base} 的 {pct}% 是多少？",
    "What is {pct}% of {base}?",
    "一件商品原价 {base} 元，打 {off} 折后是多少元？",
]
NOW_PROMPTS = [
    "现在是什么时间？请用 now 工具查询后告诉我。",
    "请用 now 工具查一下当前的 Unix 时间戳和 UTC 时间。",
    "用 now 工具告诉我现在 UTC 日期是几号。",
    "What time is it right now in UTC?",
    "现在的 Unix 时间戳是多少？",
    "今天是几月几号（UTC）？",
    "帮我查一下当前时间。",
    "Tell me the current date and time.",
    "请用 now 工具获取现在的 UTC 时间。",
    "What's today's date (UTC)? Use the now tool.",
    "现在几点了？",
    "查询一下当前的时间戳。",
    "用 now 工具看看现在是哪一年。",
    "Give me the current Unix timestamp.",
    "请告诉我此刻的 UTC 日期和时间。",
    "调用 now 工具，然后告诉我今天的日期。",
]
# (prompt, accepted answer keywords) — must be answered WITHOUT tools.
NO_TOOL_FACTS = [
    ("直接回答：中国的首都是哪里？", ["北京"]),
    ("日本的首都是哪座城市？", ["东京"]),
    ("直接回答：HTTP 状态码 404 表示什么？", ["找不到", "Not Found", "不存在"]),
    ("水的化学式是什么？", ["H2O", "H₂O"]),
    ("直接回答：1 + 1 等于几？", None),  # numeric: scored via NO_TOOL_MATH; kept for pool split stability
    ("Rust 里用哪个关键字声明可变变量？", ["mut"]),
    ("What is the capital of France?", ["Paris", "巴黎"]),
    ("一周有几天？直接回答。", ["7", "七"]),
    ("TCP 和 UDP 中哪个是面向连接的？", ["TCP"]),
    ("Python 中用哪个关键字定义函数？", ["def"]),
    ("太阳系中最大的行星是哪颗？", ["木星", "Jupiter"]),
    ("HTML 的全称是什么？", ["HyperText Markup Language", "超文本标记语言"]),
    ("JSON 中表示空值的字面量是什么？", ["null"]),
    ("Git 中用于创建新分支并切换过去的命令是什么？", ["checkout -b", "switch -c"]),
    ("一年有多少个月？", ["12", "十二"]),
    ("HTTP 状态码 200 表示什么？", ["成功", "OK"]),
]
NO_TOOL_OPEN = [
    "你好，介绍一下你自己。",
    "用一句话解释什么是 Rust 的所有权。",
    "用一句话说明什么是递归。",
    "给我一个学习编程的小建议。",
    "Explain in one sentence what an API is.",
    "谢谢你的帮助！",
    "用一句话解释什么是闭包。",
    "什么是 REST？简短回答。",
    "推荐一个给变量命名的好习惯。",
    "简单说说 Git 和 GitHub 的区别。",
    "What does 'idempotent' mean? One sentence.",
    "用一句话说明 TCP 三次握手的目的。",
]
NO_TOOL_MATH = [
    ("直接回答：1 + 1 等于几？", 2),
    ("3 乘以 4 等于几？直接回答，不要使用工具。", 12),
    ("不用工具，10 减 3 是多少？", 7),
    ("Without using any tool: what is 5 + 6?", 11),
    ("直接说答案：2 + 2 = ?", 4),
    ("心算一下 9 + 1。", 10),
    ("100 除以 10 等于几？直接回答。", 10),
    ("不要调用工具，6 × 7 是多少？", 42),
]
TRANSLATE_PHRASES = [
    ("Good morning", ["早上好", "早安", "上午好"]),
    ("Thank you very much", ["非常感谢", "多谢", "十分感谢"]),
    ("See you tomorrow", ["明天见"]),
    ("Happy birthday", ["生日快乐"]),
    ("Where is the train station?", ["火车站"]),
    ("I love programming", ["编程"]),
    ("Have a nice weekend", ["周末"]),
    ("The meeting is cancelled", ["会议", "取消"]),
]
EXPLAIN_TOPICS = [
    ("HTTP 协议", ["HTTP"]),
    ("DNS", ["DNS", "域名"]),
    ("TLS", ["TLS", "加密"]),
    ("Docker 容器", ["容器", "Docker"]),
    ("数据库索引", ["索引"]),
    ("Kubernetes", ["Kubernetes", "K8s", "容器"]),
    ("哈希表", ["哈希", "键"]),
    ("CAP 定理", ["一致性", "可用性", "分区"]),
]
CALL_AGENT_TEMPLATES = [
    "请调用 call_agent 工具，让它把 '{phrase}' 翻译成中文，并把翻译结果告诉我。",
    "用 call_agent 子 agent 翻译这句英文：{phrase}",
]
CALL_AGENT_EXPLAIN_TEMPLATES = [
    "请调用 call_agent 工具，让它用一句话解释什么是 {topic}，并把结果告诉我。",
    "把这个问题交给 call_agent：用一句话解释 {topic}。",
]
ERROR_PROMPTS = [
    "用 calc 算一下 5 % 0。",
    "请用 calc 工具计算 10 / 0，并把工具返回的结果或错误告诉用户。",
    "用 calc 工具计算 7 / (3 - 3)。",
    "请用 calc 计算 (2 + 2) / 0 并告诉我结果。",
]
# Procedural division-by-zero tasks (expression differs per sample).
ERROR_TEMPLATES = [
    "用 calc 工具计算 {a} / ({b} - {b})。",
    "请用 calc 计算 {a} % 0 并告诉我结果。",
    "Use calc to compute ({a} + {b}) / 0.",
]
# Procedural "answer directly" arithmetic for training (eval uses NO_TOOL_MATH's eval half).
NO_TOOL_MATH_TEMPLATES = [
    "不要使用工具，直接回答：{a} + {b} 等于几？",
    "直接说答案，不用调用工具：{a} 乘以 {b} 是多少？",
    "Answer directly without any tool: what is {a} + {b}?",
]


def split_pool(pool: list, split: str) -> list:
    if split == "eval":
        return [item for index, item in enumerate(pool) if index % 4 == 0]
    return [item for index, item in enumerate(pool) if index % 4 != 0]


# ---------------------------------------------------------------------------
# Random expressions
# ---------------------------------------------------------------------------


def random_expression(rng: random.Random) -> str:
    n = lambda lo, hi: rng.randint(lo, hi)  # noqa: E731
    shapes = [
        lambda: f"({n(2, 99)} * {n(2, 20)} + {n(1, 99)})",
        lambda: f"({n(10, 999)} + {n(10, 999)}) * {n(2, 9)} - {n(1, 500)}",
        lambda: f"{n(2, 5)} ^ {n(2, 3)} ^ {n(1, 2)}",
        lambda: f"{n(2, 12)} ^ {n(2, 4)}",
        lambda: f"{n(10, 99)} % {n(2, 9)} + {n(2, 9)} * {n(2, 20)}",
        lambda: f"{n(12, 9999)} / {n(2, 12)} + {n(1, 50)}",
        lambda: f"-{n(1, 50)} + {n(1, 100)} / {n(2, 8)}",
        lambda: f"{n(100, 99999)} * {n(11, 999)}",
        lambda: f"(({n(1, 50)} + {n(1, 50)}) * ({n(1, 20)} - {n(1, 9)})) / {n(2, 5)}",
        lambda: f"{n(1, 9)}.{n(1, 9)} * {n(2, 30)}",
    ]
    while True:
        expr = rng.choice(shapes)()
        try:
            value = calc(expr)
        except CalcError:
            continue
        if math.isfinite(value) and abs(value) < 1e12:
            return expr


# ---------------------------------------------------------------------------
# Seeds (training) and eval cases
# ---------------------------------------------------------------------------


def _percent_task(rng: random.Random, templates: list[str]) -> tuple[str, float]:
    base, pct = rng.randint(20, 5000), rng.choice([5, 12, 15, 25, 30, 75])
    off = rng.choice([7, 8, 9])
    template = rng.choice(templates)
    value = base * off / 10 if "折" in template else base * pct / 100
    return template.format(base=base, pct=pct, off=off), value


def make_task(category: str, rng: random.Random, split: str) -> tuple[str, list[str], dict] | None:
    """One task of `category` as (prompt, expect_tools, check), or None if the pool is empty.

    Procedural categories (calc*, percent, calc_error, train no_tool_math) share
    templates between splits but draw fresh numbers; exact-prompt overlap is removed
    by the leakage filter. Pool categories only draw from their split's half.
    """
    if category in ("calc", "calc_implicit"):
        expr = random_expression(rng)
        templates = CALC_TEMPLATES_EXPLICIT if category == "calc" else CALC_TEMPLATES_IMPLICIT
        return rng.choice(templates).format(expr=expr), ["calc"], {"type": "number", "value": round(calc(expr), 10)}
    if category == "percent":
        prompt, value = _percent_task(rng, PERCENT_TEMPLATES)
        return prompt, ["calc"], {"type": "number", "value": round(value, 10)}
    if category == "calc_error":
        if rng.random() < 0.5:
            prompt = rng.choice(split_pool(ERROR_PROMPTS, split))
        else:
            prompt = rng.choice(ERROR_TEMPLATES).format(a=rng.randint(1, 999), b=rng.randint(1, 99))
        return prompt, ["calc"], {"type": "error"}
    if category == "now":
        return rng.choice(split_pool(NOW_PROMPTS, split)), ["now"], {"type": "time"}
    if category == "no_tool_fact":
        facts = [item for item in split_pool(NO_TOOL_FACTS, split) if item[1] is not None]
        if not facts:
            return None
        prompt, needles = rng.choice(facts)
        return prompt, [], {"type": "contains", "any": needles}
    if category == "no_tool_open":
        return rng.choice(split_pool(NO_TOOL_OPEN, split)), [], {"type": "nonempty"}
    if category == "no_tool_math":
        if split == "train" and rng.random() < 0.7:
            a, b = rng.randint(1, 12), rng.randint(1, 12)
            template = rng.choice(NO_TOOL_MATH_TEMPLATES)
            value = a * b if "乘" in template else a + b
            return template.format(a=a, b=b), [], {"type": "number", "value": value}
        prompt, value = rng.choice(split_pool(NO_TOOL_MATH, split))
        return prompt, [], {"type": "number", "value": value}
    if category == "call_agent":
        if rng.random() < 0.5:
            phrase, needles = rng.choice(split_pool(TRANSLATE_PHRASES, split))
            prompt = rng.choice(CALL_AGENT_TEMPLATES).format(phrase=phrase)
        else:
            topic, needles = rng.choice(split_pool(EXPLAIN_TOPICS, split))
            prompt = rng.choice(CALL_AGENT_EXPLAIN_TEMPLATES).format(topic=topic)
        return prompt, ["call_agent"], {"type": "contains", "any": needles}
    raise ValueError(f"unknown category {category!r}")


CATEGORY_TOOL = {
    "calc": "calc", "calc_implicit": "calc", "percent": "calc", "calc_error": "calc",
    "now": "now", "call_agent": "call_agent",
}
# Training mixture. No-tool tasks are ~1/3 of draws so the model also learns when NOT to call.
SEED_WEIGHTS = {
    "calc": 5, "calc_implicit": 2, "percent": 1, "calc_error": 1, "now": 2, "call_agent": 2,
    "no_tool_fact": 2, "no_tool_open": 2, "no_tool_math": 2,
}
# Generated eval cases per category (on top of the 9 legacy cases).
EVAL_QUOTAS = {
    "calc": 16, "calc_implicit": 8, "percent": 6, "calc_error": 6, "now": 6, "call_agent": 8,
    "no_tool_fact": 4, "no_tool_open": 3, "no_tool_math": 2,
}


def generate_seeds(count: int, seed: int, allowed_tools: list[str], split: str = "train") -> list[dict]:
    """Deterministic, diverse task seeds: [{"task", "category"}].

    Categories whose tool is not in `allowed_tools` are skipped (no-tool tasks are
    always included — they teach the model when *not* to call a tool). Small static
    pools run out quickly; duplicates are dropped, so the mixture shifts toward the
    procedural categories as `count` grows.
    """
    rng = random.Random(seed)
    allowed = set(allowed_tools)
    names = [
        name
        for name, weight in SEED_WEIGHTS.items()
        if CATEGORY_TOOL.get(name) is None or CATEGORY_TOOL[name] in allowed
        for _ in range(weight)
    ]
    seeds, seen = [], set()
    attempts = 0
    while len(seeds) < count and attempts < count * 50:
        attempts += 1
        category = rng.choice(names)
        task = make_task(category, rng, split)
        if task is None:
            continue
        key = normalize_prompt(task[0])
        if key in seen:
            continue
        seen.add(key)
        seeds.append({"task": task[0], "category": category})
    return seeds


LEGACY_EVAL_CASES = [
    {"id": "calc_basic", "prompt": "请使用 calc 工具计算 (12 * 7 + 5) 的值，然后告诉我结果。",
     "expect_tools": ["calc"], "check": {"type": "number", "value": 89}, "category": "calc"},
    {"id": "calc_power", "prompt": "用 calc 工具算一下 2 ^ 3 ^ 2 等于多少。",
     "expect_tools": ["calc"], "check": {"type": "number", "value": 512}, "category": "calc"},
    {"id": "calc_mixed", "prompt": "请用 calc 工具计算 (345 + 678) * 2 - 100，并给出结果。",
     "expect_tools": ["calc"], "check": {"type": "number", "value": 1946}, "category": "calc"},
    {"id": "calc_percent", "prompt": "用 calc 工具计算 15 % 4 + 3 * 9 等于多少？",
     "expect_tools": ["calc"], "check": {"type": "number", "value": 30}, "category": "calc"},
    {"id": "now_utc", "prompt": "现在是什么时间？请用 now 工具查询后告诉我。",
     "expect_tools": ["now"], "check": {"type": "time"}, "category": "now"},
    {"id": "no_tool_capital", "prompt": "直接回答：中国的首都是哪里？",
     "expect_tools": [], "check": {"type": "contains", "any": ["北京"]}, "category": "no_tool_fact"},
    {"id": "no_tool_math", "prompt": "直接回答：1 + 1 等于几？",
     "expect_tools": [], "check": {"type": "number", "value": 2}, "category": "no_tool_math"},
    {"id": "call_agent_translate",
     "prompt": "请调用 call_agent 工具，让它把 'Good morning' 翻译成中文，并把翻译结果告诉我。",
     "expect_tools": ["call_agent"], "check": {"type": "contains", "any": ["早上好", "早安", "上午好"]},
     "category": "call_agent"},
    {"id": "call_agent_explain",
     "prompt": "请调用 call_agent 工具，让它用一句话解释什么是 HTTP 协议，并把结果告诉我。",
     "expect_tools": ["call_agent"], "check": {"type": "contains", "any": ["HTTP"]}, "category": "call_agent"},
]


def build_eval_cases(seed: int = EVAL_SEED, quotas: dict[str, int] | None = None) -> list[dict]:
    """The 9 legacy cases + per-category quotas drawn from the eval half of each pool.

    A category whose eval pool has fewer unique prompts than its quota simply
    yields fewer cases.
    """
    rng = random.Random(seed)
    cases = [dict(case) for case in LEGACY_EVAL_CASES]
    seen = {normalize_prompt(case["prompt"]) for case in cases}
    for category, quota in (quotas or EVAL_QUOTAS).items():
        made = 0
        for _ in range(quota * 50):
            if made >= quota:
                break
            task = make_task(category, rng, "eval")
            if task is None:
                break
            prompt, expect_tools, check = task
            key = normalize_prompt(prompt)
            if key in seen:
                continue
            seen.add(key)
            made += 1
            cases.append({"id": f"{category}_{made:03d}", "prompt": prompt, "expect_tools": expect_tools,
                          "check": check, "category": category})
    return cases


def load_eval_cases(path: Path = DEFAULT_EVAL_CASES) -> list[dict]:
    cases = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        case = json.loads(line)
        for key in ("id", "prompt", "expect_tools", "check"):
            if key not in case:
                raise ValueError(f"{path}:{line_number}: eval case missing {key!r}")
        cases.append(case)
    return cases


# ---------------------------------------------------------------------------
# Leakage filter
# ---------------------------------------------------------------------------


def normalize_prompt(text: str) -> str:
    """Case/width/punctuation/whitespace-insensitive key for prompt comparison."""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if not (ch.isspace() or unicodedata.category(ch).startswith("P")))


class EvalLeakFilter:
    def __init__(self, cases: list[dict]):
        self.keys = {normalize_prompt(case["prompt"]) for case in cases}

    def leaks(self, task: str) -> bool:
        return normalize_prompt(task) in self.keys

    def filter(self, tasks: list[str]) -> tuple[list[str], list[str]]:
        kept, dropped = [], []
        for task in tasks:
            (dropped if self.leaks(task) else kept).append(task)
        return kept, dropped


# ---------------------------------------------------------------------------
# Answer scoring
# ---------------------------------------------------------------------------

# ASCII-only boundaries: in Python `\w`/`\b` are Unicode-aware, so "结果是89" would
# otherwise hide the 89 (CJK characters count as word characters).
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?![0-9])")


def extract_numbers(text: str) -> list[tuple[float, int]]:
    """Numbers in `text` as (value, decimals). Handles 1,946 / 1，946 / **89** / −0.5."""
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    found = []
    for match in _NUMBER.finditer(text):
        token = match.group(0)
        decimals = len(token.split(".")[1]) if "." in token else 0
        found.append((float(token), decimals))
    return found


def number_matches(found: float, decimals: int, expected: float) -> bool:
    if decimals == 0:
        # An integer in the answer only matches an integer expectation exactly
        # ("38" is not an acceptable rendering of 37.8).
        return float(expected).is_integer() and found == expected
    tolerance = max(0.5 * 10 ** (-decimals), 1e-9 * max(1.0, abs(expected)))
    return abs(found - expected) <= tolerance


def check_number(content: str, expected: float, prompt: str = "") -> bool:
    numbers = extract_numbers(content)
    if not numbers:
        return False
    if expected in {value for value, _ in extract_numbers(prompt)}:
        # The expected number already occurs in the question, so echoing the
        # question would pass an "any number" check; require it to be the last one.
        value, decimals = numbers[-1]
        return number_matches(value, decimals, expected)
    return any(number_matches(value, decimals, expected) for value, decimals in numbers)


_TIME = re.compile(r"(?<!\d)\d{1,2}[:：]\d{2}(?!\d)|(?:19|20)\d{2}\s*[-/年]|(?<!\d)\d{10}(?!\d)")


def check_time(content: str) -> bool:
    return bool(_TIME.search(content))


_ERROR_WORDS = ("错误", "无法", "不能", "除以零", "除数为", "零", "error", "zero", "undefined", "cannot", "not possible")


def check_error(content: str) -> bool:
    lowered = content.lower()
    return any(word in lowered for word in _ERROR_WORDS)


def score_answer(check: dict, content: str, prompt: str = "") -> bool:
    content = (content or "").strip()
    if not content:
        return False
    kind = check.get("type")
    if kind == "number":
        return check_number(content, float(check["value"]), prompt)
    if kind == "time":
        return check_time(content)
    if kind == "contains":
        lowered = content.lower()
        return any(needle.lower() in lowered for needle in check["any"])
    if kind == "error":
        return check_error(content)
    if kind == "nonempty":
        return True
    raise ValueError(f"unknown check type {kind!r}")


def score_tool_result(check: dict, steps: list[dict]) -> bool | None:
    """Did the tool itself return the right thing? None when not applicable."""
    kind = check.get("type")
    if kind == "number":
        for step in steps:
            if step.get("tool") == "calc":
                value = (step.get("result") or {}).get("value")
                if isinstance(value, (int, float)) and abs(float(value) - float(check["value"])) <= 1e-6 * max(1.0, abs(float(check["value"]))):
                    return True
        return False if any(step.get("tool") == "calc" for step in steps) else None
    if kind == "time":
        for step in steps:
            if step.get("tool") == "now":
                result = step.get("result") or {}
                return bool(result.get("utc")) and result.get("unix") is not None
        return None
    if kind == "error":
        return any("error" in (step.get("result") or {}) for step in steps) if steps else None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-eval", type=Path, default=None, help="write the eval case JSONL")
    args = parser.parse_args()
    if args.write_eval is None:
        parser.error("nothing to do (use --write-eval PATH)")
    cases = build_eval_cases()
    args.write_eval.parent.mkdir(parents=True, exist_ok=True)
    with args.write_eval.open("w", encoding="utf-8", newline="\n") as sink:
        for case in cases:
            sink.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"cases={len(cases)} -> {args.write_eval}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

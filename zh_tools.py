"""
zh_tools.py - Tool Calling for MicroForge Chinese Language Models
==================================================================
Tool calling is not a special model capability: the model only ever emits text. It is
the combination of
  1. a text protocol    <TOOL_CALL>{"name":"calc","arguments":{"expr":"12*7"}}</TOOL_CALL>
  2. SFT data           question -> tool call -> tool result -> grounded answer
  3. a runtime loop     stop at </TOOL_CALL>, execute, append <TOOL_RESULT>..., resume

This module provides:
  - TOOLS: built-in safe tools (calc / now / str_len) and `format_system_prompt`
  - synthesize_tool_dataset / write_tool_dataset: programmatic multi-turn SFT data
  - ToolCallConstraint: logits processor forcing a valid `{"name":"<tool>",...` opening
  - run_agent: the generate -> execute -> resume loop on top of GPTModel.generate
  - evaluate_tool_agent: tool-selection / JSON-validity / grounded-answer metrics
"""

from __future__ import annotations

import ast
import datetime as _dt
import json
import math
import operator
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import micro_forge as mf
from zh_dataset import _SAMPLE_ZH_DOCS, _SAMPLE_ZH_SFT, encode_chat
from zh_tokenizer import (
    ASSIST_TOKEN,
    EOS_ID,
    TOOL_CALL_END_TOKEN,
    TOOL_CALL_TOKEN,
    TOOL_RESULT_END_TOKEN,
    TOOL_RESULT_TOKEN,
    BaseTokenizer,
)


# ---------------------------------------------------------------------------
# Built-in Tools
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolSpec:
    name: str
    signature: str
    description: str
    fn: Callable[..., str]


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CALC_CHAR_MAP = str.maketrans({"×": "*", "÷": "/", "（": "(", "）": ")", "^": "**", "＋": "+", "－": "-"})


def _eval_node(node: ast.AST) -> Union[int, float]:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_node(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 1e6):
            raise ValueError("指数运算超出范围")
        return _BINOPS[type(node.op)](left, right)
    raise ValueError("只支持数字、括号与 + - * / // % ** 运算")


def format_number(v: Union[int, float]) -> str:
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("结果不是有限数")
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        if abs(v) < 1e-4 or abs(v) >= 1e15:
            return f"{v:.6g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def safe_calc(expr: str) -> str:
    """Evaluate an arithmetic expression via a whitelisted AST walk (never eval())."""
    cleaned = str(expr).translate(_CALC_CHAR_MAP).strip()
    if not cleaned or len(cleaned) > 120:
        raise ValueError("表达式为空或过长")
    return format_number(_eval_node(ast.parse(cleaned, mode="eval").body))


_WEEKDAYS = "一二三四五六日"


def format_datetime(t: _dt.datetime) -> str:
    return f"{t:%Y-%m-%d %H:%M:%S} 星期{_WEEKDAYS[t.weekday()]}"


TOOLS: Dict[str, ToolSpec] = {
    "calc": ToolSpec("calc", "calc(expr)", "计算数学表达式", lambda expr: safe_calc(expr)),
    "now": ToolSpec("now", "now()", "查询当前日期时间", lambda: format_datetime(_dt.datetime.now())),
    "str_len": ToolSpec("str_len", "str_len(text)", "统计文本字数", lambda text: str(len(str(text)))),
}
ALL_TOOL_NAMES: List[str] = list(TOOLS)


def format_system_prompt(tool_names: Sequence[str]) -> str:
    if not tool_names:
        return "你是中文助手。当前没有可用工具。"
    specs = "；".join(f"{TOOLS[n].signature} {TOOLS[n].description}" for n in tool_names)
    return f"你是中文助手。可用工具：{specs}。"


def parse_tool_call(text: str) -> Tuple[str, Dict]:
    obj = json.loads(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        raise ValueError("缺少 name 字段")
    args = obj.get("arguments") or {}
    if not isinstance(args, dict):
        raise ValueError("arguments 必须是 JSON 对象")
    return obj["name"], args


def execute_tool(name: str, args: Dict, allowed: Sequence[str]) -> str:
    if name not in allowed or name not in TOOLS:
        return f"错误：未知工具 {name}"
    try:
        return TOOLS[name].fn(**args)
    except TypeError:
        return f"错误：{TOOLS[name].signature} 参数不正确"
    except ZeroDivisionError:
        return "错误：除数不能为零"
    except SyntaxError:
        return "错误：表达式语法错误"
    except (ValueError, OverflowError) as e:
        return f"错误：{e}"


# ---------------------------------------------------------------------------
# Synthetic Multi-Turn Tool-Calling SFT Data
# ---------------------------------------------------------------------------

_OP_WORDS = {"+": ["加", "加上"], "-": ["减", "减去"], "*": ["乘以", "乘"], "/": ["除以"]}

_NOW_QUESTIONS = {
    "time": ["现在几点了？", "现在几点？", "请告诉我现在的时间。", "现在是什么时间？", "帮我看一下现在几点。"],
    "date": ["今天几号？", "今天是几月几号？", "今天的日期是什么？", "请问今天是哪一天？"],
    "weekday": ["今天星期几？", "今天是周几？", "请问今天是星期几？"],
}

_REFUSALS = {
    "calc": ["抱歉，当前没有可用的计算工具，无法帮你精确计算。", "抱歉，我现在没有计算工具，无法给出准确结果。"],
    "now": ["抱歉，当前没有时间查询工具，无法获取现在的时间。", "抱歉，我无法查询当前的日期和时间。"],
    "str_len": ["抱歉，当前没有字数统计工具。", "抱歉，我现在无法准确统计字数。"],
}

_SMALL_TALK = [
    ("你好", "你好！有什么可以帮你的吗？"),
    ("您好", "您好！请问有什么需要帮忙的？"),
    ("你是谁？", "我是一个中文小助手，可以借助工具回答问题。"),
    ("谢谢", "不客气，随时为你服务。"),
    ("谢谢你的帮助", "不用谢，很高兴能帮到你。"),
    ("再见", "再见，祝你一切顺利！"),
]


def _rand_calc(rnd: random.Random) -> Tuple[str, str]:
    """Return (question, canonical expression)."""
    kind = rnd.random()
    if kind < 0.45:
        op = rnd.choice("+-*/")
        if op == "/":
            b = rnd.randint(2, 50)
            a = b * rnd.randint(1, 99) if rnd.random() < 0.7 else rnd.randint(1, 999)
        else:
            a, b = rnd.randint(1, 999), rnd.randint(1, 999)
        expr = f"{a}{op}{b}"
        if rnd.random() < 0.6:
            w = rnd.choice(_OP_WORDS[op])
            q = rnd.choice([f"{a}{w}{b}等于多少？", f"{a}{w}{b}是多少？", f"帮我算一下{a}{w}{b}", f"请问{a}{w}{b}得几？"])
        else:
            q = rnd.choice([f"{expr}=?", f"计算 {expr}", f"{expr} 等于几？", f"帮我算算 {expr}"])
    elif kind < 0.8:
        a, b, c = rnd.randint(1, 99), rnd.randint(1, 99), rnd.randint(1, 99)
        op1, op2 = rnd.choice("+-*"), rnd.choice("+-*")
        expr = f"({a}{op1}{b}){op2}{c}" if rnd.random() < 0.4 else f"{a}{op1}{b}{op2}{c}"
        q = rnd.choice([f"{expr} 等于多少？", f"请计算 {expr}", f"帮我算一下 {expr}", f"{expr}=?"])
    elif kind < 0.92:
        a, p = rnd.randint(10, 9999), rnd.choice([5, 10, 15, 20, 25, 30, 40, 50, 75, 80])
        expr = f"{a}*{p}/100"
        q = rnd.choice([f"{a}的{p}%是多少？", f"算一下{a}的百分之{p}"])
    else:
        a = rnd.randint(2, 99)
        expr = f"{a}**2"
        q = rnd.choice([f"{a}的平方是多少？", f"{a}的平方等于几？"])
    return q, expr


def _rand_text_snippet(rnd: random.Random) -> str:
    doc = rnd.choice(_SAMPLE_ZH_DOCS)
    n = rnd.randint(2, 14)
    start = rnd.randint(0, max(0, len(doc) - n))
    return doc[start : start + n].strip("，。、；：") or doc[:4]


def _episode(rnd: random.Random, tools: Sequence[str], kind: str) -> Tuple[List[Dict], Optional[str]]:
    """One user turn and the assistant's full response. Returns (messages, expected_tool)."""
    if kind == "chat":
        r = rnd.random()
        if r < 0.15:
            q = rnd.choice(["你能做什么？", "你有哪些功能？", "你可以用什么工具？"])
            if tools:
                a = "我可以使用这些工具帮你：" + "、".join(TOOLS[n].description for n in tools) + "。"
            else:
                a = "我目前没有可用工具，只能和你聊天。"
        elif r < 0.45:
            q, a = rnd.choice(_SMALL_TALK)
        else:
            item = rnd.choice(_SAMPLE_ZH_SFT)
            q, a = item["prompt"], item["response"]
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}], None

    if kind == "calc":
        q, expr = _rand_calc(rnd)
        args, result = {"expr": expr}, safe_calc(expr)
        answer = rnd.choice([f"计算结果是 {result}。", f"{expr} = {result}。", f"答案是 {result}。", f"结果等于 {result}。"])
    elif kind == "now":
        sub = rnd.choice(list(_NOW_QUESTIONS))
        q = rnd.choice(_NOW_QUESTIONS[sub])
        t = _dt.datetime(2024, 1, 1) + _dt.timedelta(seconds=rnd.randint(0, 4 * 365 * 86400))
        args, result = {}, format_datetime(t)
        answer = {
            "time": f"现在是 {t:%H:%M:%S}。",
            "date": f"今天是 {t:%Y-%m-%d}。",
            "weekday": f"今天是星期{_WEEKDAYS[t.weekday()]}。",
        }[sub]
    elif kind == "str_len":
        text = _rand_text_snippet(rnd)
        q = rnd.choice([f"「{text}」有几个字？", f"“{text}”一共多少个字？", f"帮我数一下「{text}」的字数", f"统计「{text}」的字符数"])
        args, result = {"text": text}, str(len(text))
        answer = rnd.choice([f"一共有 {result} 个字。", f"共 {result} 个字。", f"这段文字有 {result} 个字。"])
    else:
        raise ValueError(f"Unknown episode kind: {kind!r}")

    if kind not in tools:
        return [{"role": "user", "content": q}, {"role": "assistant", "content": rnd.choice(_REFUSALS[kind])}], None
    return [
        {"role": "user", "content": q},
        {"role": "assistant", "tool_call": {"name": kind, "arguments": args}},
        {"role": "tool", "content": result},
        {"role": "assistant", "content": answer},
    ], kind


_KIND_WEIGHTS = [("calc", 0.40), ("now", 0.15), ("str_len", 0.20), ("chat", 0.25)]


def synthesize_tool_dataset(num_samples: int = 6000, seed: int = 42, multi_turn_ratio: float = 0.12) -> List[Dict]:
    """
    Generate executable, verified tool-calling conversations. 70% of samples expose all
    tools; the rest expose a random subset, so the model must read the system prompt and
    refuse when the needed tool is missing instead of calling a tool that does not exist.
    """
    rnd = random.Random(seed)
    kinds, weights = zip(*_KIND_WEIGHTS)
    records: List[Dict] = []
    for _ in range(num_samples):
        tools = ALL_TOOL_NAMES if rnd.random() < 0.7 else [n for n in ALL_TOOL_NAMES if rnd.random() < 0.5]
        messages: List[Dict] = [{"role": "system", "content": format_system_prompt(tools)}]
        first_kind = rnd.choices(kinds, weights)[0]
        turn, expect = _episode(rnd, tools, first_kind)
        messages.extend(turn)
        if rnd.random() < multi_turn_ratio:
            messages.extend(_episode(rnd, tools, rnd.choices(kinds, weights)[0])[0])
        records.append({"messages": messages, "meta": {"tools": list(tools), "kind": first_kind, "expect_tool": expect}})
    return records


def write_tool_dataset(path: Union[str, Path], num_samples: int = 6000, seed: int = 42) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in synthesize_tool_dataset(num_samples, seed)]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Constrained Decoding & Agent Loop
# ---------------------------------------------------------------------------

class ToolCallConstraint:
    """
    Logits processor for GPTModel.generate. Right after <TOOL_CALL> it only allows tokens
    that keep the output a prefix of `{"name":"<allowed tool>","arguments":`, so a small
    model can neither misspell a tool name nor invent one. Everything else is unconstrained.
    """

    def __init__(self, tokenizer: BaseTokenizer, tool_names: Sequence[str]):
        self.call_id = tokenizer.added_token_id(TOOL_CALL_TOKEN)
        self.end_id = tokenizer.added_token_id(TOOL_CALL_END_TOKEN)
        self.prefixes = [f'{{"name":"{n}","arguments":' for n in tool_names]
        self.max_prefix = max((len(p) for p in self.prefixes), default=0)
        self.id_str = [tokenizer.decode([i], skip_special=False) for i in range(tokenizer.vocab_size)]
        self._cache: Dict[str, np.ndarray] = {}

    def _allowed(self, partial: str) -> np.ndarray:
        mask = self._cache.get(partial)
        if mask is None:
            mask = np.zeros(len(self.id_str), dtype=bool)
            for i, s in enumerate(self.id_str):
                if s:
                    cand = partial + s
                    mask[i] = any(p.startswith(cand) or cand.startswith(p) for p in self.prefixes)
            self._cache[partial] = mask
        return mask

    def __call__(self, tokens: np.ndarray, logits: np.ndarray) -> np.ndarray:
        if not self.prefixes:
            return logits
        row = tokens[0]
        start = None
        for j in range(len(row) - 1, max(-1, len(row) - 2 - self.max_prefix), -1):
            if row[j] == self.end_id:
                return logits
            if row[j] == self.call_id:
                start = j
                break
        if start is None:
            return logits
        partial = "".join(self.id_str[int(t)] for t in row[start + 1 :])
        if not any(p.startswith(partial) and len(partial) < len(p) for p in self.prefixes):
            return logits
        out = logits.copy()
        out[:, ~self._allowed(partial)] = -np.inf
        return out


def run_agent(
    model: mf.GPTModel,
    tokenizer: BaseTokenizer,
    messages: List[Dict],
    tool_names: Sequence[str],
    max_rounds: int = 4,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    constrain: bool = True,
) -> Tuple[str, List[Dict]]:
    """
    Run generate -> parse -> execute -> resume until the model emits <EOS>.
    `messages` (ending with a user turn) is extended in place with assistant/tool turns.
    Returns (final_answer, events) where events trace every tool call and the answer.
    """
    call_id = tokenizer.added_token_id(TOOL_CALL_TOKEN)
    end_id = tokenizer.added_token_id(TOOL_CALL_END_TOKEN)
    result_ids = (tokenizer.added_token_id(TOOL_RESULT_TOKEN), tokenizer.added_token_id(TOOL_RESULT_END_TOKEN))
    assist_id = tokenizer.added_token_id(ASSIST_TOKEN)
    processor = ToolCallConstraint(tokenizer, tool_names) if constrain else None
    max_ctx = model.rope.cos.shape[2]

    ids, _ = encode_chat(messages, tokenizer, add_generation_prompt=True)
    events: List[Dict] = []
    for _ in range(max_rounds):
        budget = min(max_new_tokens, max_ctx - len(ids))
        if budget <= 0:
            events.append({"type": "error", "text": f"上下文超出模型长度 {max_ctx}"})
            return "（上下文已满，请清空对话历史）", events

        out = model.generate(
            np.asarray([ids], dtype=np.int64),
            max_new_tokens=budget,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_token_ids=(EOS_ID, end_id),
            logits_processor=processor,
        )
        new = out[0, len(ids):].tolist()
        ids = ids + new

        if new and new[-1] == end_id and call_id in new:
            start = len(new) - 1 - new[::-1].index(call_id)
            pre_text = tokenizer.decode(new[:start]).strip()
            raw = tokenizer.decode(new[start + 1 : -1])
            try:
                name, args = parse_tool_call(raw)
                result = execute_tool(name, args, tool_names)
                call = {"name": name, "arguments": args}
            except ValueError as e:  # json.JSONDecodeError subclasses ValueError
                name, args = None, None
                result = f"错误：工具调用格式无效（{e}）"
                call = {"name": "invalid", "arguments": {"raw": raw}}
            events.append({"type": "tool_call", "raw": raw, "name": name, "arguments": args, "result": result})
            messages.append({"role": "assistant", "content": pre_text, "tool_call": call})
            messages.append({"role": "tool", "content": result})
            ids = ids + [result_ids[0]] + tokenizer.encode(result.strip()) + [result_ids[1], assist_id]
            continue

        if call_id in new:
            # Opened <TOOL_CALL> but hit the token budget before </TOOL_CALL>
            events.append({"type": "error", "text": "工具调用未闭合（已达到 max_new_tokens）"})
            new = new[: new.index(call_id)]
        answer = tokenizer.decode(new).strip()
        events.append({"type": "answer", "text": answer, "finished": bool(new and new[-1] == EOS_ID)})
        messages.append({"role": "assistant", "content": answer})
        return answer, events

    events.append({"type": "error", "text": f"超过最大工具调用轮数 {max_rounds}"})
    return "（达到最大工具调用轮数）", events


def evaluate_tool_agent(
    model: mf.GPTModel,
    tokenizer: BaseTokenizer,
    records: Sequence[Dict],
    max_samples: int = 40,
    constrain: bool = True,
) -> Dict[str, float]:
    """
    End-to-end agent metrics on held-out conversations (first user turn only, real tools):
      tool_select_acc : called the expected tool, or correctly called none
      json_valid      : fraction of emitted tool calls that parse as valid JSON
      answer_grounded : for tool cases, final answer quotes the real tool result
    """
    n = sel_ok = calls = json_ok = tool_cases = grounded = 0
    for rec in records[:max_samples]:
        msgs = rec["messages"]
        first_user = next(i for i, m in enumerate(msgs) if m["role"] == "user")
        meta = rec.get("meta", {})
        tools = meta.get("tools", ALL_TOOL_NAMES)
        expect = meta.get("expect_tool")
        history = [dict(m) for m in msgs[: first_user + 1]]
        answer, events = run_agent(model, tokenizer, history, tools, max_rounds=2, constrain=constrain)

        first_call = next((e for e in events if e["type"] == "tool_call"), None)
        got = first_call["name"] if first_call else None
        n += 1
        sel_ok += int(got == expect)
        if first_call is not None:
            calls += 1
            json_ok += int(first_call["name"] is not None)
        if expect is not None:
            tool_cases += 1
            if got == expect and not first_call["result"].startswith("错误"):
                grounded += int(any(part in answer for part in first_call["result"].split()))
    return {
        "n": float(n),
        "tool_select_acc": sel_ok / max(1, n),
        "json_valid": json_ok / max(1, calls),
        "answer_grounded": grounded / max(1, tool_cases),
    }

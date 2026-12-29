"""Torch-free tests for the training / eval pipeline.

Covers: message normalization, server-equivalent prompt construction (tool answer
hint, tool-result serialization), assistant-only label masking with a fake chat
template, calc semantics, seed determinism, eval leakage filtering, answer scoring,
eval aggregation, and the code dataset generator.

    python -I -X utf8 -m unittest discover -s training -p "test_*.py"
"""

import json
import os
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TRAINING_DIR = Path(__file__).resolve().parent
REPO = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import agent_tasks  # noqa: E402
import chat_format as cf  # noqa: E402
import code_train  # noqa: E402
import eval_agent  # noqa: E402
import gen_agent_sft  # noqa: E402
import generate_code_data  # noqa: E402
import tool_sft_train  # noqa: E402

CALC_TOOL = {
    "type": "function",
    "function": {"name": "calc", "description": "calc", "parameters": {"type": "object", "properties": {}}},
}
NOW_TOOL = {
    "type": "function",
    "function": {"name": "now", "description": "now", "parameters": {"type": "object", "properties": {}}},
}


class FakeQwenTokenizer:
    """Minimal stand-in for the Qwen2.5 chat template; one token per character."""

    eos_token = "<|im_end|>"
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None):
        assert tokenize is False
        out = []
        system = None
        rest = list(messages)
        if rest and rest[0]["role"] == "system":
            system = rest.pop(0)["content"]
        if tools:
            system = (system or "You are Qwen.") + "\n\n# Tools\n<tools>\n" + "\n".join(
                json.dumps(tool, ensure_ascii=False) for tool in tools
            ) + "\n</tools>"
        if system is not None:
            out.append(f"<|im_start|>system\n{system}<|im_end|>\n")
        for message in rest:
            if message["role"] == "tool":
                out.append(f"<|im_start|>user\n<tool_response>\n{message['content']}\n</tool_response><|im_end|>\n")
                continue
            body = message["content"]
            for call in message.get("tool_calls") or []:
                body += "\n<tool_call>\n" + json.dumps(
                    {"name": call["function"]["name"], "arguments": call["function"]["arguments"]},
                    ensure_ascii=False,
                ) + "\n</tool_call>"
            out.append(f"<|im_start|>{message['role']}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}

    @staticmethod
    def decode(ids):
        return "".join(chr(i) for i in ids)


def trajectory():
    return [
        {"role": "user", "content": "算 2 ^ 10"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "calc", "arguments": "{\"expr\": \"2 ^ 10\"}"}}],
        },
        {"role": "tool", "content": "{\"expr\": \"2 ^ 10\", \"value\": 1024.0}"},
        {"role": "assistant", "content": "结果是 1024。"},
    ]


def supervised_text(example):
    return FakeQwenTokenizer.decode([t for t, label in zip(example["input_ids"], example["labels"]) if label != -100])


# ---------------------------------------------------------------------------
# chat_format
# ---------------------------------------------------------------------------


class NormalizationTests(unittest.TestCase):
    def test_arguments_string_becomes_object_and_bad_json_is_preserved(self):
        messages = cf.normalize_messages(
            [
                {"role": "assistant", "content": None, "tool_calls": [
                    {"function": {"name": "calc", "arguments": "{\"expr\":\"1+1\"}"}},
                    {"function": {"name": "calc", "arguments": "not json"}},
                    {"name": "now", "arguments": ""},
                ]},
            ]
        )
        calls = messages[0]["tool_calls"]
        self.assertEqual(messages[0]["content"], "")
        self.assertEqual(calls[0]["function"]["arguments"], {"expr": "1+1"})
        self.assertEqual(calls[1]["function"]["arguments"], {"_raw_arguments": "not json"})
        self.assertEqual(calls[2]["function"], {"name": "now", "arguments": {}})

    def test_tool_message_drops_extra_fields(self):
        messages = cf.normalize_messages([{"role": "tool", "content": "x", "tool_call_id": "1", "name": "calc"}])
        self.assertEqual(messages, [{"role": "tool", "content": "x"}])

    def test_tool_content_is_reserialized_like_rust(self):
        history = cf.to_server_history(trajectory())
        self.assertEqual(history[2]["content"], '{"expr":"2 ^ 10","value":1024.0}')
        self.assertEqual(cf.canonical_tool_content("plain text"), "plain text")
        self.assertEqual(cf.server_tool_content({"utc": "时间", "unix": 1}), '{"utc":"时间","unix":1}')


class ToolAnswerHintTests(unittest.TestCase):
    RUST_CONST = re.compile(r'const\s+TOOL_ANSWER_HINT\s*:\s*&str\s*=\s*"((?:[^"\\]|\\.)*)"\s*;', re.S)

    def test_hint_matches_rust_source(self):
        found = {}
        for path in (REPO / "src").rglob("*.rs"):
            for match in self.RUST_CONST.finditer(path.read_text(encoding="utf-8")):
                found[str(path.relative_to(REPO))] = match.group(1)
        if not found:
            self.skipTest("Rust sources not present")
        for path, value in found.items():
            self.assertNotIn("\\", value, f"{path}: escapes not supported by this check")
            self.assertEqual(value, cf.TOOL_ANSWER_HINT, f"TOOL_ANSWER_HINT drifted in {path}")

    def test_hint_insert_append_and_idempotent(self):
        no_tool = [{"role": "user", "content": "hi"}]
        self.assertEqual(cf.apply_tool_answer_hint(no_tool), no_tool)

        inserted = cf.apply_tool_answer_hint([{"role": "user", "content": "q"}, {"role": "tool", "content": "{}"}])
        self.assertEqual(inserted[0], {"role": "system", "content": cf.TOOL_ANSWER_HINT})

        original = [{"role": "system", "content": "S"}, {"role": "tool", "content": "{}"}]
        appended = cf.apply_tool_answer_hint(original)
        self.assertEqual(appended[0]["content"], "S\n\n" + cf.TOOL_ANSWER_HINT)
        self.assertEqual(original[0]["content"], "S", "input must not be mutated")
        self.assertEqual(cf.apply_tool_answer_hint(appended), appended)

        empty_system = cf.apply_tool_answer_hint([{"role": "system", "content": ""}, {"role": "tool", "content": "{}"}])
        self.assertEqual(empty_system[0]["content"], cf.TOOL_ANSWER_HINT)

    def test_step_examples_mirror_agent_loop(self):
        steps = cf.build_step_examples(cf.to_server_history(trajectory()))
        self.assertEqual(len(steps), 2)
        first_prompt, first_target = steps[0]
        self.assertEqual([m["role"] for m in first_prompt], ["user"])
        self.assertTrue(first_target["tool_calls"])
        final_prompt, final_target = steps[1]
        self.assertEqual(final_prompt[0], {"role": "system", "content": cf.TOOL_ANSWER_HINT})
        self.assertEqual(final_target["content"], "结果是 1024。")


class MaskingTests(unittest.TestCase):
    def test_completion_text_requires_prefix_and_end_marker(self):
        self.assertEqual(cf.completion_text("P", "Panswer<|im_end|>\n"), "answer<|im_end|>")
        with self.assertRaises(ValueError):
            cf.completion_text("P", "Xanswer<|im_end|>")
        with self.assertRaises(ValueError):
            cf.completion_text("P", "Panswer")

    def test_mask_completion_truncates_prompt_from_left(self):
        encoded = cf.mask_completion([1, 2, 3, 4], [7, 8], max_length=4)
        self.assertEqual(encoded["input_ids"], [3, 4, 7, 8])
        self.assertEqual(encoded["labels"], [-100, -100, 7, 8])
        self.assertEqual(encoded["attention_mask"], [1, 1, 1, 1])
        self.assertIsNone(cf.mask_completion([1], [7, 8], max_length=2))
        self.assertIsNone(cf.mask_completion([1], [], max_length=8))

    def test_encode_turn_supervises_only_the_assistant_turn(self):
        tokenizer = FakeQwenTokenizer()
        prompt, target = cf.build_step_examples(cf.to_server_history(trajectory()))[1]
        encoded = cf.encode_turn(tokenizer, prompt, target, [CALC_TOOL], 4096)
        self.assertEqual(supervised_text(encoded), "结果是 1024。<|im_end|>")
        prompt_text = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tools=[CALC_TOOL])
        self.assertEqual(FakeQwenTokenizer.decode(encoded["input_ids"][: len(prompt_text)]), prompt_text)
        self.assertIn(cf.TOOL_ANSWER_HINT, prompt_text)

    def test_tool_call_turn_target_contains_tool_call(self):
        prompt, target = cf.build_step_examples(cf.to_server_history(trajectory()))[0]
        encoded = cf.encode_turn(FakeQwenTokenizer(), prompt, target, [CALC_TOOL], 4096)
        text = supervised_text(encoded)
        self.assertTrue(text.startswith("\n<tool_call>"))
        self.assertTrue(text.endswith("</tool_call><|im_end|>"))
        self.assertNotIn("<|im_start|>", text)

    def test_pad_batch(self):
        batch = cf.pad_batch(
            [{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
             {"input_ids": [5], "attention_mask": [1], "labels": [5]}],
            pad_token_id=0,
        )
        self.assertEqual(batch["input_ids"][1], [5, 0, 0])
        self.assertEqual(batch["attention_mask"][1], [1, 0, 0])
        self.assertEqual(batch["labels"][1], [5, -100, -100])

    def test_training_arguments_filters_unknown_kwargs(self):
        import dataclasses

        @dataclasses.dataclass
        class Old:
            output_dir: str = ""
            evaluation_strategy: str = "no"
            gradient_checkpointing: bool = False

        with mock.patch("builtins.print"):
            built = cf.training_arguments(Old, output_dir="x", eval_strategy="epoch", gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False}, bogus=1)
        self.assertEqual((built.output_dir, built.evaluation_strategy, built.gradient_checkpointing),
                         ("x", "epoch", True))


class ModelDirTests(unittest.TestCase):
    def test_env_override_and_hf_home_setdefault(self):
        with mock.patch.dict(os.environ, {"VESPER_MODEL_DIR": "/tmp/vm"}, clear=False):
            os.environ.pop("HF_HOME", None)
            self.assertEqual(cf.default_model_dir(), Path("/tmp/vm"))
            cf.setup_hf_home()
            self.assertEqual(Path(os.environ["HF_HOME"]), Path("/tmp/vm") / "huggingface")
            os.environ["HF_HOME"] = "/custom"
            cf.setup_hf_home()
            self.assertEqual(os.environ["HF_HOME"], "/custom")
        with mock.patch.dict(os.environ, {"VESPER_MODEL_DIR": ""}, clear=False):
            self.assertTrue(str(cf.default_model_dir()).endswith("Vesper-model"))


# ---------------------------------------------------------------------------
# training scripts (example construction only)
# ---------------------------------------------------------------------------


class ToolSftExampleTests(unittest.TestCase):
    def test_build_examples_per_step_and_tool_filtering(self):
        records = [
            {"tools": [CALC_TOOL, NOW_TOOL], "messages": trajectory()},
            {"tools": [NOW_TOOL], "messages": [
                {"role": "user", "content": "几点"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "now", "arguments": {}}}]},
                {"role": "tool", "content": "{}"},
                {"role": "assistant", "content": "现在 12:00"},
            ]},
        ]
        examples, skipped = tool_sft_train.build_examples(FakeQwenTokenizer(), records, ["calc"], 4096)
        self.assertEqual((len(examples), skipped), (2, 1))
        prompt_text = FakeQwenTokenizer.decode(examples[0]["input_ids"])
        self.assertIn('"name": "calc"', prompt_text)
        self.assertNotIn('"name": "now"', prompt_text, "tools outside --allowed-tools must not be rendered")

    def test_code_rows_mask_prompt(self):
        row = {"instruction": "写个函数", "language": "rust", "code": "fn main() {}"}
        examples, skipped = code_train.encode_rows(FakeQwenTokenizer(), [row], None, 4096)
        self.assertEqual(skipped, 0)
        self.assertEqual(supervised_text(examples[0]), "fn main() {}<|im_end|>")


# ---------------------------------------------------------------------------
# agent_tasks: calc semantics, seeds, leakage, scoring
# ---------------------------------------------------------------------------


class CalcSemanticsTests(unittest.TestCase):
    def test_matches_rust_calc(self):
        self.assertEqual(agent_tasks.calc("2 ^ 3 ^ 2"), 512)
        self.assertEqual(agent_tasks.calc("15 % 4 + 3 * 9"), 30)
        self.assertEqual(agent_tasks.calc("-3 + 10 / 4"), -0.5)
        self.assertEqual(agent_tasks.calc("(345 + 678) * 2 - 100"), 1946)
        self.assertEqual(agent_tasks.calc("-2 ^ 2"), -4)
        self.assertEqual(agent_tasks.calc("2 ^ -1"), 0.5)
        self.assertEqual(agent_tasks.calc("-7 % 3"), -1)
        for bad in ("1 / 0", "5 % 0", "7 / (3 - 3)"):
            with self.assertRaises(agent_tasks.CalcError):
                agent_tasks.calc(bad)


class SeedTests(unittest.TestCase):
    TOOLS = ["calc", "now", "call_agent"]

    def test_deterministic_and_unique(self):
        first = agent_tasks.generate_seeds(200, 3, self.TOOLS)
        self.assertEqual(first, agent_tasks.generate_seeds(200, 3, self.TOOLS))
        self.assertNotEqual(first, agent_tasks.generate_seeds(200, 4, self.TOOLS))
        keys = [agent_tasks.normalize_prompt(seed["task"]) for seed in first]
        self.assertEqual(len(keys), len(set(keys)))
        categories = {seed["category"] for seed in first}
        self.assertTrue({"calc", "now", "call_agent", "no_tool_fact", "no_tool_math"} <= categories)

    def test_respects_allowed_tools(self):
        seeds = agent_tasks.generate_seeds(100, 1, ["calc"])
        self.assertFalse({"now", "call_agent"} & {seed["category"] for seed in seeds})

    def test_generated_calc_seeds_are_evaluable(self):
        rng = random.Random(0)
        for _ in range(200):
            value = agent_tasks.calc(agent_tasks.random_expression(rng))
            self.assertLess(abs(value), 1e12)


class LeakageTests(unittest.TestCase):
    def test_normalize_prompt_ignores_case_width_punctuation_space(self):
        self.assertEqual(agent_tasks.normalize_prompt("直接回答：中国的首都是哪里？"),
                         agent_tasks.normalize_prompt("直接回答: 中国的首都是哪里?"))
        self.assertEqual(agent_tasks.normalize_prompt("Use CALC"), agent_tasks.normalize_prompt("use calc"))

    def test_eval_file_matches_builder_and_has_legacy_cases(self):
        cases = agent_tasks.load_eval_cases(agent_tasks.DEFAULT_EVAL_CASES)
        self.assertEqual(cases, agent_tasks.build_eval_cases(), "regenerate data/eval_cases.jsonl")
        ids = {case["id"] for case in cases}
        self.assertTrue({c["id"] for c in agent_tasks.LEGACY_EVAL_CASES} <= ids)
        self.assertEqual(len(ids), len(cases))

    def test_training_seeds_and_data_do_not_leak(self):
        leak = agent_tasks.EvalLeakFilter(agent_tasks.load_eval_cases(agent_tasks.DEFAULT_EVAL_CASES))
        for task, _ in gen_agent_sft.SEEDS:
            self.assertFalse(leak.leaks(task), task)
        data = REPO / "data" / "agent_tool_sft.jsonl"
        for line in data.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            self.assertFalse(leak.leaks(record["task"]), record["task"])
            for message in record["messages"]:
                if message["role"] == "tool":
                    self.assertNotIn("http://", message["content"])

    def test_collect_seeds_filters_eval_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = Path(tmp) / "cases.jsonl"
            leaked_task = gen_agent_sft.SEEDS[0][0]
            cases.write_text(json.dumps({"id": "x", "prompt": leaked_task.replace("，", ","),
                                         "expect_tools": ["calc"], "check": {"type": "nonempty"}},
                                        ensure_ascii=False) + "\n", encoding="utf-8")
            args = gen_agent_sft.parse_args(["--num-seeds", "40", "--seed", "1", "--eval-cases", str(cases)])
            seeds, dropped = gen_agent_sft.collect_seeds(args, ["calc", "now", "call_agent"])
            self.assertEqual(dropped, 1)
            self.assertNotIn(leaked_task, [seed["task"] for seed in seeds])
            self.assertTrue(all("category" in seed for seed in seeds))


class ScoringTests(unittest.TestCase):
    def test_number_boundaries(self):
        score = agent_tasks.score_answer
        number = lambda v: {"type": "number", "value": v}  # noqa: E731
        self.assertTrue(score(number(89), "结果是89。"))
        self.assertTrue(score(number(89), "结果是 **89**"))
        self.assertTrue(score(number(1946), "答案：1,946"))
        self.assertTrue(score(number(-0.5), "结果是 −0.5"))
        self.assertTrue(score(number(2), "1 + 1 = 2"), "last number may equal expected")
        self.assertFalse(score(number(2), "89.0"), "old substring check accepted this")
        self.assertFalse(score(number(2), "结果是 12"))
        self.assertFalse(score(number(30), "300"))
        self.assertTrue(score(number(37.800000000000004), "约等于 37.8"))
        self.assertFalse(score(number(37.8), "约等于 38"))
        self.assertTrue(score(number(1249.25), "1249.25"))

    def test_number_in_prompt_must_be_final(self):
        prompt = "100 除以 10 等于几？"
        self.assertFalse(agent_tasks.score_answer({"type": "number", "value": 10}, "100 除以 10 等于 20", prompt))
        self.assertTrue(agent_tasks.score_answer({"type": "number", "value": 10}, "100 除以 10 等于 10。", prompt))

    def test_time_error_contains(self):
        score = agent_tasks.score_answer
        self.assertTrue(score({"type": "time"}, "现在是14:30（UTC）"))
        self.assertTrue(score({"type": "time"}, "今天是 2026年12月29日"))
        self.assertTrue(score({"type": "time"}, "时间戳 1798301610"))
        self.assertFalse(score({"type": "time"}, "我不知道现在几点"))
        self.assertFalse(score({"type": "time"}, "比例是 1:5000000"))
        self.assertTrue(score({"type": "error"}, "除数不能为零"))
        self.assertFalse(score({"type": "error"}, "结果是 5"))
        self.assertTrue(score({"type": "contains", "any": ["Paris"]}, "the capital is paris"))
        self.assertFalse(score({"type": "nonempty"}, "   "))

    def test_tool_result_scoring(self):
        steps = [{"tool": "calc", "arguments": {"expr": "1+1"}, "result": {"expr": "1+1", "value": 2.0}}]
        self.assertTrue(agent_tasks.score_tool_result({"type": "number", "value": 2}, steps))
        self.assertFalse(agent_tasks.score_tool_result({"type": "number", "value": 3}, steps))
        self.assertIsNone(agent_tasks.score_tool_result({"type": "number", "value": 2}, []))
        self.assertTrue(agent_tasks.score_tool_result({"type": "error"}, [{"tool": "calc", "result": {"error": "x"}}]))


class EvalAgentTests(unittest.TestCase):
    CASE = {"id": "c", "prompt": "用 calc 算 (12 * 7 + 5)", "expect_tools": ["calc"],
            "check": {"type": "number", "value": 89}, "category": "calc"}

    def test_request_sends_explicit_tools(self):
        args = eval_agent.parse_args([])
        body = eval_agent.agent_request(self.CASE, ["calc", "now", "call_agent"], args)
        self.assertEqual(body["tools"], ["calc", "now", "call_agent"])
        self.assertEqual(args.tools, ",".join(cf.DEFAULT_TOOLS))

    def test_answer_judged_on_final_content_not_tool_result(self):
        steps = [{"tool": "calc", "arguments": {"expr": "(12*7+5)"}, "result": {"value": 89.0}}]
        wrong = eval_agent.score_run(self.CASE, {"steps": steps, "content": "我算好了"}, None)
        self.assertTrue(wrong["tools_ok"])
        self.assertTrue(wrong["tool_result_ok"])
        self.assertFalse(wrong["answer_ok"])
        self.assertFalse(wrong["passed"])
        self.assertEqual(wrong["steps"][0]["arguments"], {"expr": "(12*7+5)"})

        right = eval_agent.score_run(self.CASE, {"steps": steps, "content": "结果是 89"}, None)
        self.assertTrue(right["passed"])

        no_tool_case = dict(self.CASE, expect_tools=[])
        self.assertFalse(eval_agent.score_run(no_tool_case, {"steps": steps, "content": "89"}, None)["tools_ok"])
        self.assertFalse(eval_agent.score_run(self.CASE, {}, "timeout")["passed"])

    def test_aggregate_and_summary_keep_legacy_keys(self):
        good = dict(eval_agent.score_run(self.CASE, {"steps": [{"tool": "calc", "result": {"value": 89}}],
                                                     "content": "89"}, None), latency_ms=10)
        bad = dict(eval_agent.score_run(self.CASE, {"content": "?"}, None), latency_ms=30)
        result = eval_agent.aggregate_case(self.CASE, [good, good, bad])
        self.assertAlmostEqual(result["pass_rate"], 2 / 3)
        self.assertTrue(result["passed"])
        summary = eval_agent.summarize([result])
        for key in ("total", "passed", "tools_ok", "answer_ok", "empty_final", "total_calls",
                    "duplicate_calls", "errors", "avg_latency_ms"):
            self.assertIn(key, summary)
        self.assertEqual(summary["runs"], 3)
        low, high = summary["pass_rate_ci95"]
        self.assertLess(low, 2 / 3)
        self.assertGreater(high, 2 / 3)
        self.assertIn("calc", summary["by_category"])

    def test_select_cases_skips_unavailable_tools(self):
        cases = [self.CASE, dict(self.CASE, id="n", expect_tools=["now"], category="now")]
        selected, skipped = eval_agent.select_cases(cases, ["calc"], "")
        self.assertEqual(([c["id"] for c in selected], skipped), (["c"], ["n"]))
        selected, _ = eval_agent.select_cases(cases, ["calc", "now"], "now")
        self.assertEqual([c["id"] for c in selected], ["n"])

    def test_wilson_interval(self):
        self.assertEqual(eval_agent.wilson_interval(0, 0), (0.0, 0.0))
        low, high = eval_agent.wilson_interval(10, 10)
        self.assertGreater(low, 0.65)
        self.assertEqual(high, 1.0)


class GenAgentSftTests(unittest.TestCase):
    def test_api_error_message_is_clean(self):
        body = '{"error":{"message":"division by zero","type":"invalid_request_error"}}'
        self.assertEqual(gen_agent_sft.api_error_message(body), "division by zero")
        self.assertEqual(gen_agent_sft.api_error_message('{"error":"bad"}'), "bad")
        self.assertEqual(gen_agent_sft.api_error_message("oops"), "oops")


# ---------------------------------------------------------------------------
# code dataset
# ---------------------------------------------------------------------------


class CodeDataTests(unittest.TestCase):
    def test_rows_unique_and_split_has_no_code_overlap(self):
        rows = generate_code_data.generate_rows(300, 42)
        keys = [(row["instruction"], row["code"]) for row in rows]
        self.assertEqual(len(keys), len(set(keys)))
        train, val = generate_code_data.split_rows(rows, 0.1, 42)
        self.assertTrue(val)
        self.assertFalse({row["code"] for row in train} & {row["code"] for row in val})
        self.assertEqual(len(train) + len(val), len(rows))
        self.assertEqual(rows, generate_code_data.generate_rows(300, 42))

    def test_checked_in_csvs_do_not_overlap(self):
        train = code_train.load_rows(REPO / "data" / "code_train.csv")
        val = code_train.load_rows(REPO / "data" / "code_val.csv")
        self.assertFalse({row["code"] for row in train} & {row["code"] for row in val})


if __name__ == "__main__":
    unittest.main()

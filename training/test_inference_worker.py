"""不加载模型权重的 worker 单测：消息归一化 + Qwen 工具聊天模板渲染。

归一化逻辑在 chat_format.py（inference_worker.py 从那里导入），所以这些测试
不需要 torch；模板渲染测试需要 transformers 和本地 adapter，缺失时自动跳过。

运行：python -m unittest training/test_inference_worker.py
"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat_format as worker  # noqa: E402  (same functions inference_worker uses)

CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "calc",
        "description": "calculate",
        "parameters": {
            "type": "object",
            "properties": {"expr": {"type": "string"}},
            "required": ["expr"],
        },
    },
}


class NormalizeMessagesTests(unittest.TestCase):
    def test_tool_call_arguments_string_become_object(self):
        messages = worker.normalize_messages(
            [
                {"role": "user", "content": "1+1"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "calc", "arguments": "{\"expr\": \"1+1\"}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "2"},
            ]
        )
        self.assertEqual(messages[1]["content"], "")
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["name"], "calc")
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], {"expr": "1+1"})
        self.assertEqual(messages[2], {"role": "tool", "content": "2"})

    def test_invalid_roles_and_payloads_are_rejected(self):
        with self.assertRaises(ValueError):
            worker.normalize_messages([])
        with self.assertRaises(ValueError):
            worker.normalize_messages([{"role": "developer", "content": "x"}])
        with self.assertRaises(ValueError):
            worker.normalize_messages([{"role": "user", "content": 123}])
        with self.assertRaises(ValueError):
            worker.normalize_messages(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "x", "function": {"name": ""}}],
                    }
                ]
            )

    def test_tools_validation(self):
        self.assertIsNone(worker.normalize_tools(None))
        self.assertIsNone(worker.normalize_tools([]))
        self.assertEqual(worker.normalize_tools([CALC_TOOL]), [CALC_TOOL])
        with self.assertRaises(ValueError):
            worker.normalize_tools("not-a-list")
        with self.assertRaises(ValueError):
            worker.normalize_tools(["calc"])


class ChatTemplateTests(unittest.TestCase):
    def _tokenizer(self):
        adapter = Path(os.environ.get("VESPER_ADAPTER", str(worker.default_model_dir() / "vesper-code")))
        if not adapter.exists():
            self.skipTest(f"adapter directory not present on this machine: {adapter}")
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers is not installed")
        return AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=True)

    def test_tool_template_contains_tools_and_tool_response(self):
        tokenizer = self._tokenizer()
        messages = worker.normalize_messages(
            [
                {"role": "system", "content": "你是 Vesper。"},
                {"role": "user", "content": "1+1 等于几？"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "function": {"name": "calc", "arguments": "{\"expr\":\"1+1\"}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "{\"value\":2}"},
            ]
        )
        prompt = tokenizer.apply_chat_template(
            messages, tools=[CALC_TOOL], tokenize=False, add_generation_prompt=True
        )
        self.assertIn("<tools>", prompt)
        self.assertIn("\"name\": \"calc\"", prompt)
        self.assertIn("<tool_call>", prompt)
        self.assertIn("<tool_response>", prompt)
        self.assertIn("{\"value\":2}", prompt)
        self.assertIn("<|im_start|>assistant\n", prompt.split("</tool_response>")[-1])

    def test_real_template_masks_only_assistant_turn(self):
        """encode_turn on the real Qwen template: labels cover exactly the answer + <|im_end|>."""
        tokenizer = self._tokenizer()
        prompt = [{"role": "user", "content": "1+1 等于几？"}]
        target = {"role": "assistant", "content": "等于 2。"}
        encoded = worker.encode_turn(tokenizer, prompt, target, [CALC_TOOL], 512)
        self.assertIsNotNone(encoded)
        supervised = [t for t, label in zip(encoded["input_ids"], encoded["labels"]) if label != -100]
        self.assertEqual(tokenizer.decode(supervised), "等于 2。<|im_end|>")


if __name__ == "__main__":
    unittest.main()

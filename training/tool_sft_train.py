#!/usr/bin/env python3
"""自进化流水线第 2 步：用 gen_agent_sft.py 产出的轨迹 JSONL 做 LoRA 工具调用 SFT。

每条记录包含 `tools`（OpenAI 格式工具定义）与 `messages`（assistant 带 tool_calls、
tool 消息带 JSON 结果）。训练文本用 Qwen 的 chat template（带 tools）渲染，与
`training/inference_worker.py` 的推理格式一致。

用法：

    # 在已有 adapter 上继续训练（保留代码能力）
    py training/tool_sft_train.py --data data/agent_tool_sft.jsonl ^
        --resume-adapter C:\\Vesper-model\\vesper-code ^
        --output C:\\Vesper-model\\vesper-code-tool --epochs 2 --local-files-only

    # 从零开始一个 LoRA adapter
    py training/tool_sft_train.py --data data/agent_tool_sft.jsonl --output C:\\Vesper-model\\vesper-code-tool
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", r"C:\Vesper-model\huggingface")

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def to_qwen_messages(messages: list[dict]) -> list[dict]:
    """规整成 Qwen 聊天模板可接受的结构：tool_calls.arguments 必须是 JSON 对象。"""
    converted = []
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function") if isinstance(call.get("function"), dict) else call
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments) if arguments.strip() else {}
                    except json.JSONDecodeError:
                        arguments = {"_raw_arguments": arguments}
                if not isinstance(arguments, dict):
                    arguments = {"_value": arguments}
                calls.append(
                    {
                        "type": "function",
                        "function": {"name": function["name"], "arguments": arguments},
                    }
                )
            converted.append({"role": "assistant", "content": content, "tool_calls": calls})
        elif role == "tool":
            converted.append({"role": "tool", "content": content})
        else:
            converted.append({"role": role, "content": content})
    return converted


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from None
            if not record.get("messages"):
                raise ValueError(f"missing messages at {path}:{line_number}")
            records.append(record)
    if not records:
        raise ValueError(f"no training records in {path}")
    return records


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA SFT for Vesper tool calling")
    parser.add_argument("--data", type=Path, default=Path("data/agent_tool_sft.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(r"C:\Vesper-model\vesper-code-tool"))
    parser.add_argument(
        "--resume-adapter",
        type=Path,
        default=None,
        help="继续训练已有 adapter（例如 C:\\Vesper-model\\vesper-code），而不是新建 LoRA",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA-enabled PyTorch is required for this training script. "
            f"Current torch CUDA build: {torch.version.cuda!r}."
        )
    if args.local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    records = load_records(args.data)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = []
    for record in records:
        tools = record.get("tools") or None
        rendered = tokenizer.apply_chat_template(
            to_qwen_messages(record["messages"]),
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append({"text": rendered})
    print(f"records={len(records)} sample_chars={len(texts[0]['text'])}")

    use_bf16 = torch.cuda.is_bf16_supported()
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        use_kernels=False,
        local_files_only=args.local_files_only,
    )
    if args.resume_adapter is not None:
        if not args.resume_adapter.exists():
            raise FileNotFoundError(f"resume adapter not found: {args.resume_adapter}")
        model = PeftModel.from_pretrained(base, str(args.resume_adapter), is_trainable=True)
        print(f"resumed adapter={args.resume_adapter}")
    else:
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(base, lora)

    dataset = Dataset.from_list(texts)
    gradient_accumulation_steps = max(1, args.gradient_accumulation)
    steps_per_epoch = math.ceil(
        len(dataset) / (args.batch_size * gradient_accumulation_steps)
    )
    warmup_steps = max(1, math.ceil(steps_per_epoch * args.epochs * 0.03))
    args.output.mkdir(parents=True, exist_ok=True)
    training = SFTConfig(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=warmup_steps,
        logging_steps=1,
        save_steps=max(steps_per_epoch * args.epochs, 1000),
        bf16=use_bf16,
        fp16=not use_bf16,
        max_length=args.max_length,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        use_cache=False,
        optim="adamw_torch",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=training,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    print(f"adapter={args.output}")


if __name__ == "__main__":
    main()

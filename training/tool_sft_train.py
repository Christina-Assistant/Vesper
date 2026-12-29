#!/usr/bin/env python3
"""自进化流水线第 2 步：用 gen_agent_sft.py 产出的轨迹 JSONL 做 LoRA 工具调用 SFT。

每条记录包含 `tools`（OpenAI 格式工具定义）与 `messages`（assistant 带 tool_calls、
tool 消息带 JSON 结果）。

与推理严格对齐（见 training/chat_format.py）：

- 每条轨迹按 assistant 轮次拆成多个样本：prompt = 该轮之前的历史，并按
  `/v1/agent` 的规则在已有工具结果时注入 TOOL_ANSWER_HINT 系统提示；prompt 用
  `add_generation_prompt=True` 渲染，和 inference_worker.py 完全一致；
- 只对 assistant 输出（tool_call 文本 / 最终回答 + `<|im_end|>`）计 loss，
  系统提示、工具定义、用户输入、工具结果全部是 -100；
- tool 结果按 Rust 端 `Value::to_string()` 的紧凑格式重新序列化。

用法：

    # 在已有 adapter 上继续训练（保留代码能力）
    py training/tool_sft_train.py --data data/agent_tool_sft.jsonl ^
        --resume-adapter C:\\Vesper-model\\vesper-code ^
        --output C:\\Vesper-model\\vesper-code-tool --epochs 2 --local-files-only

    # 从零开始一个 LoRA adapter
    py training/tool_sft_train.py --data data/agent_tool_sft.jsonl

默认路径基于 VESPER_MODEL_DIR（Windows 默认 C:\\Vesper-model，其他系统 ~/Vesper-model）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chat_format import (  # noqa: E402
    DEFAULT_TOOLS,
    build_step_examples,
    default_model_dir,
    encode_turn,
    pad_batch,
    setup_hf_home,
    to_server_history,
    training_arguments,
)

setup_hf_home()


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


def filter_tools(record_tools: list[dict] | None, allowed: list[str] | None) -> list[dict] | None:
    """Render with the same tool list the eval / server request uses.

    If `allowed` is given, keep only those tools (in record order). Records whose
    calls use a tool outside `allowed` are rejected by the caller.
    """
    tools = record_tools or []
    if allowed is not None:
        tools = [tool for tool in tools if tool.get("function", {}).get("name") in allowed]
    return tools or None


def used_tools(messages: list[dict]) -> set[str]:
    names = set()
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call.get("function"), dict) else call
            names.add(function.get("name"))
    return names


def build_examples(tokenizer, records: list[dict], allowed: list[str] | None, max_length: int):
    examples = []
    skipped = 0
    for record in records:
        messages = to_server_history(record["messages"])
        if allowed is not None and not used_tools(messages) <= set(allowed):
            skipped += 1
            continue
        tools = filter_tools(record.get("tools"), allowed)
        for prompt, target in build_step_examples(messages):
            encoded = encode_turn(tokenizer, prompt, target, tools, max_length)
            if encoded is None:
                skipped += 1
                continue
            examples.append(encoded)
    return examples, skipped


def parse_args():
    model_dir = default_model_dir()
    parser = argparse.ArgumentParser(description="LoRA SFT for Vesper tool calling")
    parser.add_argument("--data", type=Path, default=Path("data/agent_tool_sft.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, default=model_dir / "vesper-code-tool")
    parser.add_argument(
        "--resume-adapter",
        type=Path,
        default=None,
        help="继续训练已有 adapter（例如 <VESPER_MODEL_DIR>/vesper-code），而不是新建 LoRA",
    )
    parser.add_argument(
        "--allowed-tools",
        default=",".join(DEFAULT_TOOLS),
        help="渲染进 prompt 的工具列表，必须与 eval_agent.py --tools 一致；传 '*' 表示用记录里的全部工具",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--val-ratio", type=float, default=0.1, help="按样本切出的验证集比例（0 关闭）")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA-enabled PyTorch is required for this training script. "
            f"Current torch CUDA build: {torch.version.cuda!r}."
        )
    if args.local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    allowed = None
    if args.allowed_tools.strip() != "*":
        allowed = [name.strip() for name in args.allowed_tools.split(",") if name.strip()]

    records = load_records(args.data)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    random.Random(args.seed).shuffle(records)
    val_count = int(len(records) * args.val_ratio) if args.val_ratio > 0 else 0
    val_records, train_records = records[:val_count], records[val_count:]
    train_examples, skipped = build_examples(tokenizer, train_records, allowed, args.max_length)
    val_examples, _ = build_examples(tokenizer, val_records, allowed, args.max_length)
    if not train_examples:
        raise ValueError("no usable training examples (check --allowed-tools and --max-length)")
    trained_tokens = sum(sum(1 for label in ex["labels"] if label != -100) for ex in train_examples)
    print(
        f"records={len(train_records)}+{len(val_records)}(val) examples={len(train_examples)} "
        f"val_examples={len(val_examples)} skipped={skipped} supervised_tokens={trained_tokens} "
        f"tools={allowed if allowed is not None else 'record'}"
    )

    use_bf16 = torch.cuda.is_bf16_supported()
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        local_files_only=args.local_files_only,
    )
    base.config.use_cache = False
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
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    def collate(features):
        batch = pad_batch(features, tokenizer.pad_token_id)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}

    gradient_accumulation_steps = max(1, args.gradient_accumulation)
    steps_per_epoch = math.ceil(len(train_examples) / (args.batch_size * gradient_accumulation_steps))
    total_steps = steps_per_epoch * args.epochs
    print(f"optimizer_steps={total_steps}")
    if total_steps < 50:
        print("warning: fewer than 50 optimizer steps — generate more data (gen_agent_sft.py --num-seeds)")
    warmup_steps = max(1, math.ceil(total_steps * 0.03))
    args.output.mkdir(parents=True, exist_ok=True)
    training = training_arguments(
        TrainingArguments,
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=warmup_steps,
        logging_steps=1,
        save_steps=max(total_steps, 1000),
        eval_strategy="epoch" if val_examples else "no",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        optim="adamw_torch",
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=train_examples,
        eval_dataset=val_examples or None,
        data_collator=collate,
    )
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    print(f"adapter={args.output}")


if __name__ == "__main__":
    main()

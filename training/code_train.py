import argparse
import csv
import math
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", r"C:\Vesper-model\huggingface")

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def load_rows(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))

    if not rows:
        raise ValueError("Training CSV contains no rows")

    missing = [name for name in ("instruction", "language", "code") if name not in rows[0]]
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}")

    return [
        {
            "text": (
                f"<|im_start|>system\n"
                "你是 Vesper，只生成安全、可编译的代码，并简洁说明关键点。"
                f"<|im_end|>\n"
                f"<|im_start|>user\n"
                f"[{row['language']}]\n{row['instruction']}<|im_end|>\n"
                f"<|im_start|>assistant\n"
                f"{row['code']}<|im_end|>"
            )
        }
        for row in rows
    ]


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Vesper for Rust and frontend code")
    parser.add_argument("--data", type=Path, default=Path("data/code_train.csv"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument(
        "--output", type=Path, default=Path(r"C:\Vesper-model\vesper-code")
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA-enabled PyTorch is required for this training script. "
            f"Current torch CUDA build: {torch.version.cuda!r}. "
            "Install a CUDA-enabled PyTorch build, then verify "
            "torch.cuda.is_available() returns True."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        use_kernels=False,
    )

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)

    dataset = Dataset.from_list(load_rows(args.data))
    gradient_accumulation_steps = 8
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
        logging_steps=10,
        save_steps=100,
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

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", r"C:\Vesper-model\huggingface")

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer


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
    parser.add_argument("--max-length", type=int, default=2048)
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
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
    args.output.mkdir(parents=True, exist_ok=True)
    training = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=8,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        logging_steps=10,
        save_steps=100,
        bf16=torch.cuda.is_available(),
        fp16=not torch.cuda.is_available(),
        optim="adamw_torch",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training,
        train_dataset=dataset,
        processing_class=tokenizer,
        max_seq_length=args.max_length,
    )
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    print(f"adapter={args.output}")


if __name__ == "__main__":
    main()

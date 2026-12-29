"""LoRA fine-tuning of the Vesper code model.

Two modes:

- CSV instruction data (default, `data/code_train.csv`): each row is rendered with
  the model's own chat template, exactly like the inference worker renders a
  request, and loss is computed **only on the assistant answer** (prompt tokens are
  -100). If `data/code_val.csv` exists (or `--val-data` is given) it is used as the
  evaluation set.
- `--knowledge-base`: continued language-model training over MySQL knowledge
  chunks (full-text loss; there are no question/answer labels).

Paths default to VESPER_MODEL_DIR (Windows: C:\\Vesper-model, else ~/Vesper-model).
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chat_format import (  # noqa: E402
    default_model_dir,
    encode_turn,
    pad_batch,
    setup_hf_home,
    training_arguments,
)

setup_hf_home()

DEFAULT_VAL = Path("data/code_val.csv")


def load_rows(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))

    if not rows:
        raise ValueError(f"Training CSV contains no rows: {path}")

    missing = [name for name in ("instruction", "language", "code") if name not in rows[0]]
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}")
    return rows


def row_messages(row: dict, system: str | None):
    prompt = []
    if system:
        prompt.append({"role": "system", "content": system})
    prompt.append({"role": "user", "content": f"[{row['language']}]\n{row['instruction'].strip()}"})
    return prompt, {"role": "assistant", "content": row["code"]}


def encode_rows(tokenizer, rows, system, max_length):
    examples = []
    skipped = 0
    for row in rows:
        prompt, target = row_messages(row, system)
        encoded = encode_turn(tokenizer, prompt, target, None, max_length)
        if encoded is None:
            skipped += 1
            continue
        examples.append(encoded)
    return examples, skipped


def load_knowledge_rows(database_url: str):
    import pymysql  # only needed for --knowledge-base

    parsed = urlparse(database_url)
    database = parsed.path.lstrip("/")
    if parsed.scheme != "mysql" or not parsed.hostname or not parsed.username or not database:
        raise ValueError("VESPER_MYSQL_URL must be a MySQL URL with a database name")

    connection = pymysql.connect(
        host=parsed.hostname,
        port=parsed.port or 3306,
        user=unquote(parsed.username),
        password=unquote(parsed.password or ""),
        database=unquote(database),
        charset="utf8mb4",
        connect_timeout=10,
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT d.title, d.source, c.content
                FROM vesper_knowledge_documents AS d
                JOIN vesper_knowledge_chunks AS c ON c.document_id = d.id
                WHERE TRIM(c.content) <> ''
                ORDER BY d.id, c.chunk_index
                """
            )
            rows = cursor.fetchall()
    finally:
        connection.close()

    if not rows:
        raise ValueError("Knowledge database contains no training chunks")

    return [
        f"Document: {row['title']}\nSource: {row['source'] or ''}\n\n{row['content']}"
        for row in rows
    ]


def encode_texts(tokenizer, texts, max_length):
    """Full-sequence LM examples (labels == input_ids)."""
    examples = []
    eos = tokenizer.eos_token or ""
    for text in texts:
        ids = tokenizer(text + eos, add_special_tokens=False)["input_ids"][:max_length]
        if len(ids) < 2:
            continue
        examples.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)})
    return examples


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune Vesper from a CSV dataset or MySQL knowledge base"
    )
    parser.add_argument("--data", type=Path, default=Path("data/code_train.csv"))
    parser.add_argument(
        "--val-data",
        type=Path,
        default=None,
        help=f"validation CSV (default: {DEFAULT_VAL} if it exists)",
    )
    parser.add_argument(
        "--knowledge-base",
        action="store_true",
        help="train on MySQL knowledge chunks using VESPER_MYSQL_URL",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="load the model and tokenizer only from the local Hugging Face cache",
    )
    parser.add_argument("--output", type=Path, default=default_model_dir() / "vesper-code")
    parser.add_argument(
        "--system",
        default=None,
        help="optional system prompt for CSV rows; by default none is added so the "
        "template's default system prompt matches what API clients usually send",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    return parser.parse_args()


def main():
    args = parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA-enabled PyTorch is required for this training script. "
            f"Current torch CUDA build: {torch.version.cuda!r}. "
            "Install a CUDA-enabled PyTorch build, then verify "
            "torch.cuda.is_available() returns True."
        )
    if args.local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    val_examples = []
    if args.knowledge_base:
        database_url = os.environ.get("VESPER_MYSQL_URL")
        if not database_url:
            raise RuntimeError("--knowledge-base requires VESPER_MYSQL_URL to be set")
        texts = load_knowledge_rows(database_url)
        print(f"knowledge_chunks={len(texts)}")
        train_examples = encode_texts(tokenizer, texts, args.max_length)
    else:
        train_examples, skipped = encode_rows(
            tokenizer, load_rows(args.data), args.system, args.max_length
        )
        val_path = args.val_data or (DEFAULT_VAL if DEFAULT_VAL.exists() else None)
        if val_path is not None:
            val_examples, _ = encode_rows(tokenizer, load_rows(val_path), args.system, args.max_length)
        print(
            f"train_examples={len(train_examples)} val_examples={len(val_examples)} "
            f"skipped_too_long={skipped}"
        )
    if not train_examples:
        raise ValueError("no usable training examples")

    use_bf16 = torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        local_files_only=args.local_files_only,
    )
    model.config.use_cache = False

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()

    def collate(features):
        batch = pad_batch(features, tokenizer.pad_token_id)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}

    gradient_accumulation_steps = max(1, args.gradient_accumulation)
    steps_per_epoch = math.ceil(len(train_examples) / (args.batch_size * gradient_accumulation_steps))
    warmup_steps = max(1, math.ceil(steps_per_epoch * args.epochs * 0.03))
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
        logging_steps=10,
        save_steps=100,
        eval_strategy="epoch" if val_examples else "no",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        optim="adamw_torch",
        report_to="none",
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

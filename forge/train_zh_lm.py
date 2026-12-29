"""
train_zh_lm.py - End-to-End Chinese Language Model Training, LoRA SFT & Inference CLI
======================================================================================
Built on top of:
  - micro_forge.py   (Pure-NumPy Autograd, GQA FlashAttention-2, RoPE, SwiGLU/MoE, LoRA, Muon/AdamW, KVCache)
  - zh_tokenizer.py  (CharTokenizer & Byte-level BPETokenizer with UTF-8 JSON persistence)
  - zh_dataset.py    (TextDataset pretraining + SFTDataset prompt-masked Q&A + built-in Chinese sample data)

Quick Start (Windows / Linux):
  # 1. Pretrain a Chinese LM (uses built-in Chinese sample corpus if --data is omitted)
  python forge/train_zh_lm.py train --out-dir forge/zh_lm_ckpt --steps 200

  # 2. Resume pretraining from a saved checkpoint
  python forge/train_zh_lm.py train --resume forge/zh_lm_ckpt/last --out-dir forge/zh_lm_ckpt --steps 350

  # 3. LoRA Supervised Fine-Tuning (SFT) on Chinese Q&A JSONL & merge back to standalone weights
  python forge/train_zh_lm.py sft --base-ckpt forge/zh_lm_ckpt/best --out-dir forge/zh_lm_sft --steps 120 --merge

  # 4. Generate Chinese text with KV-Cache
  python forge/train_zh_lm.py generate --ckpt forge/zh_lm_ckpt/best --prompt "人工智能是" --max-new-tokens 80
  python forge/train_zh_lm.py generate --ckpt forge/zh_lm_sft/best --prompt "什么是深度学习？" --chat-format

  # 5. Interactive Chinese chat REPL
  python forge/train_zh_lm.py chat --ckpt forge/zh_lm_sft/best

  # 6. Tool calling: synthesize data, train (from scratch or --base-ckpt), run the agent loop
  python forge/train_zh_lm.py tool-data --out forge/data/zh_tool_sft.jsonl --num-samples 6000
  python forge/train_zh_lm.py tool-train --out-dir forge/zh_tool_ckpt --steps 1500
  python forge/train_zh_lm.py agent --ckpt forge/zh_tool_ckpt/best --prompt "12乘以7再加5是多少？"
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure local modules in C:\log are importable regardless of current working directory
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# Default root for checkpoints / generated data. Override with VESPER_FORGE_DIR
# (e.g. a scratch disk) instead of writing next to the source files.
_OUT_DIR = Path(os.environ.get("VESPER_FORGE_DIR") or _THIS_DIR).expanduser()

# Keep OpenBLAS single-threaded on Windows to avoid thread-pool memory spikes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import numpy as np

import micro_forge as mf
from zh_dataset import (
    IGNORE_INDEX,
    ChatSFTDataset,
    SFTDataset,
    TextDataset,
    chat_texts,
    create_sample_zh_corpus,
    encode_chat,
    format_chat_prompt,
    load_chat_jsonl,
    read_text_corpus,
)
from zh_tokenizer import (
    BOS_ID,
    EOS_ID,
    TOOL_TOKENS,
    BPETokenizer,
    BaseTokenizer,
    CharTokenizer,
    load_tokenizer,
)
from zh_tools import (
    ALL_TOOL_NAMES,
    TOOLS,
    evaluate_tool_agent,
    format_system_prompt,
    run_agent,
    write_tool_dataset,
)


# ---------------------------------------------------------------------------
# Checkpoint Persistence (Save / Load / Resume)
# ---------------------------------------------------------------------------

def build_model_from_config(cfg: Dict[str, Any]) -> mf.GPTModel:
    dtype_name = cfg.get("dtype", "float32")
    mf.set_default_dtype(np.float32 if dtype_name == "float32" else np.float64)
    model = mf.GPTModel(
        vocab_size=int(cfg["vocab_size"]),
        dim=int(cfg["dim"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        n_kv_heads=cfg.get("n_kv_heads", None),
        ffn_dim=int(cfg["ffn_dim"]),
        max_seq_len=int(cfg["max_seq_len"]),
        use_checkpointing=bool(cfg.get("use_checkpointing", False)),
        attn_block_size=int(cfg.get("attn_block_size", 16)),
        num_experts=int(cfg.get("num_experts", 0)),
        moe_top_k=int(cfg.get("moe_top_k", 2)),
    )
    lora_cfg = cfg.get("lora")
    if lora_cfg and not lora_cfg.get("merged", True):
        mf.inject_lora(
            model,
            target_names=tuple(lora_cfg["targets"]),
            rank=int(lora_cfg["rank"]),
            alpha=float(lora_cfg["alpha"]),
        )
    return model


def save_checkpoint(
    ckpt_dir: Union[str, Path],
    model: mf.GPTModel,
    tokenizer: BaseTokenizer,
    config: Dict[str, Any],
    ema: Optional[mf.ModelEMA] = None,
    optimizer: Optional[mf.Optimizer] = None,
    scheduler: Optional[mf.CosineWarmupScheduler] = None,
    step: int = 0,
    best_val_loss: float = float("inf"),
) -> Path:
    out = Path(ckpt_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = dict(config)
    meta["step"] = int(step)
    meta["best_val_loss"] = None if not math.isfinite(best_val_loss) else float(best_val_loss)
    (out / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    tokenizer.save(out / "tokenizer.json")
    np.savez(out / "weights.npz", **model.state_dict())

    if ema is not None:
        np.savez(out / "ema_weights.npz", **ema.shadow)

    if optimizer is not None or scheduler is not None:
        trainer_state: Dict[str, np.ndarray] = {
            "step": np.array(step, dtype=np.int64),
            "best_val_loss": np.array(best_val_loss, dtype=np.float64),
            "ema_updates": np.array(ema.updates if ema is not None else 0, dtype=np.int64),
            "sched_step_idx": np.array(scheduler.step_idx if scheduler is not None else step, dtype=np.int64),
        }
        if optimizer is not None:
            for k, v in optimizer.state_dict().items():
                trainer_state[f"opt::{k}"] = v
        np.savez(out / "trainer_state.npz", **trainer_state)

    return out


def load_checkpoint(
    ckpt_dir: Union[str, Path],
    use_ema: bool = False,
) -> Tuple[mf.GPTModel, BaseTokenizer, Dict[str, Any], Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
    """
    Load model, tokenizer, config, optional ema_shadow, and optional trainer_state
    from a saved checkpoint directory.
    """
    path = Path(ckpt_dir)
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"Checkpoint config.json not found in {path}")

    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(path / "tokenizer.json")
    model = build_model_from_config(config)

    weights_file = path / "ema_weights.npz" if (use_ema and (path / "ema_weights.npz").exists()) else (path / "weights.npz")
    with np.load(weights_file) as data:
        state = {k: data[k] for k in data.files}
    model.load_state_dict(state)

    ema_shadow: Optional[Dict[str, np.ndarray]] = None
    if (path / "ema_weights.npz").exists():
        with np.load(path / "ema_weights.npz") as data:
            ema_shadow = {k: data[k] for k in data.files}

    trainer_state: Optional[Dict[str, np.ndarray]] = None
    if (path / "trainer_state.npz").exists():
        with np.load(path / "trainer_state.npz") as data:
            trainer_state = {k: data[k] for k in data.files}

    return model, tokenizer, config, ema_shadow, trainer_state


# ---------------------------------------------------------------------------
# Evaluation & Chinese Generation Helpers
# ---------------------------------------------------------------------------

def evaluate_clm(
    model: mf.GPTModel,
    dataset: TextDataset,
    batch_size: int,
    seq_len: int,
    max_batches: int = 16,
    ema: Optional[mf.ModelEMA] = None,
) -> Tuple[float, float]:
    """Compute validation cross-entropy loss and perplexity (PPL)."""
    model.eval()
    losses: List[float] = []

    def _run():
        with mf.no_grad():
            for x, y in dataset.iter_val_batches(batch_size=batch_size, seq_len=seq_len, max_batches=max_batches):
                logits = model(x)
                loss = mf.cross_entropy_loss(logits, y, ignore_index=IGNORE_INDEX)
                losses.append(float(loss.data))

    if ema is not None:
        with ema.apply_to(model):
            _run()
    else:
        _run()

    model.train()
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    ppl = math.exp(min(mean_loss, 20.0)) if math.isfinite(mean_loss) else float("inf")
    return mean_loss, ppl


def evaluate_sft(
    model: mf.GPTModel,
    dataset: SFTDataset,
    batch_size: int,
) -> Tuple[float, float]:
    model.eval()
    losses: List[float] = []
    with mf.no_grad():
        for x, y in dataset.iter_val_batches(batch_size=batch_size):
            logits = model(x)
            loss = mf.cross_entropy_loss(logits, y, ignore_index=IGNORE_INDEX)
            losses.append(float(loss.data))
    model.train()
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    ppl = math.exp(min(mean_loss, 20.0)) if math.isfinite(mean_loss) else float("inf")
    return mean_loss, ppl


def generate_chinese(
    model: mf.GPTModel,
    tokenizer: BaseTokenizer,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    chat_format: bool = False,
    ema: Optional[mf.ModelEMA] = None,
) -> str:
    text_in = format_chat_prompt(prompt) if chat_format else prompt
    prompt_ids = [BOS_ID] + tokenizer.encode(text_in, add_bos=False, add_eos=False)
    arr = np.asarray([prompt_ids], dtype=np.int64)

    def _gen() -> np.ndarray:
        return model.generate(
            arr,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_id=EOS_ID,
        )

    if ema is not None:
        with ema.apply_to(model):
            out_ids = _gen()
    else:
        out_ids = _gen()

    gen_part = out_ids[0, len(prompt_ids):].tolist()
    return tokenizer.decode(gen_part, skip_special=True)


def _make_optimizer(
    opt_name: str,
    named_params: List[Tuple[str, mf.Parameter]],
    lr: float,
    weight_decay: float,
) -> mf.Optimizer:
    opt_name = opt_name.lower()
    if opt_name == "muon":
        return mf.Muon(named_params, lr=lr, momentum=0.95, weight_decay=weight_decay)
    if opt_name == "adamw":
        return mf.AdamW(named_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {opt_name!r} (choose 'muon' or 'adamw')")


# ---------------------------------------------------------------------------
# Subcommand: train (Pretraining + Resume)
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # 1. Load or generate Chinese corpus
    if args.data:
        data_path = Path(args.data)
    else:
        sample_txt, _ = create_sample_zh_corpus(Path(args.out_dir) / "sample_data")
        data_path = sample_txt
        print(f"[Data] --data omitted; using built-in Chinese sample corpus: {data_path}")

    docs = read_text_corpus(data_path)
    total_chars = sum(len(d) for d in docs)
    print(f"[Data] Loaded {len(docs)} Chinese documents ({total_chars:,} chars) from {data_path}")

    # 2. Resume or build fresh Tokenizer + GPTModel
    start_step = 0
    best_val_loss = float("inf")
    ema_shadow_loaded: Optional[Dict[str, np.ndarray]] = None
    trainer_state_loaded: Optional[Dict[str, np.ndarray]] = None

    if args.resume:
        print(f"[Resume] Loading checkpoint from {args.resume} ...")
        model, tokenizer, config, ema_shadow_loaded, trainer_state_loaded = load_checkpoint(
            args.resume, use_ema=False
        )
        if trainer_state_loaded is not None:
            start_step = int(trainer_state_loaded["step"])
            best_val_loss = float(trainer_state_loaded["best_val_loss"])
        else:
            start_step = int(config.get("step", 0))
            bvl = config.get("best_val_loss")
            best_val_loss = float(bvl) if bvl is not None else float("inf")
        seq_len = int(config["max_seq_len"])
        print(
            f"[Resume] Restored step={start_step}, best_val_loss={best_val_loss:.4f}, "
            f"vocab={tokenizer.vocab_size}, params={model.num_parameters():,}"
        )
    else:
        mf.set_default_dtype(np.float32 if args.dtype == "float32" else np.float64)
        if args.tokenizer == "char":
            tokenizer = CharTokenizer().train(
                docs, min_freq=args.min_freq, max_vocab_size=args.vocab_size or None
            )
        elif args.tokenizer == "bpe":
            target_vocab = args.vocab_size if args.vocab_size else 1024
            tokenizer = BPETokenizer().train(docs, vocab_size=target_vocab, min_freq=max(2, args.min_freq))
        else:
            raise ValueError(f"Unknown tokenizer: {args.tokenizer!r}")

        seq_len = args.seq_len
        n_kv_heads = args.kv_heads if args.kv_heads else args.heads
        config = {
            "vocab_size": tokenizer.vocab_size,
            "dim": args.dim,
            "n_layers": args.layers,
            "n_heads": args.heads,
            "n_kv_heads": n_kv_heads,
            "ffn_dim": args.ffn_dim,
            "max_seq_len": seq_len,
            "use_checkpointing": bool(args.grad_checkpoint),
            "attn_block_size": args.attn_block_size,
            "num_experts": args.num_experts,
            "moe_top_k": args.moe_top_k,
            "dtype": args.dtype,
            "optimizer": args.optimizer,
            "tokenizer_type": tokenizer.tokenizer_type,
        }
        model = build_model_from_config(config)
        print(
            f"[Model] GPTModel(vocab={tokenizer.vocab_size}, dim={args.dim}, layers={args.layers}, "
            f"heads={args.heads}, kv_heads={n_kv_heads}, ffn={args.ffn_dim}, seq={seq_len}, "
            f"experts={args.num_experts}, dtype={args.dtype}) -> {model.num_parameters():,} params"
        )

    # 3. Build TextDataset
    dataset = TextDataset(docs, tokenizer=tokenizer, val_ratio=args.val_ratio)
    print(
        f"[Dataset] Total tokens={dataset.total_tokens:,} "
        f"(train={len(dataset.train_tokens):,}, val={len(dataset.val_tokens):,})"
    )

    if args.steps <= start_step:
        print(f"[Train] Target --steps ({args.steps}) <= resumed step ({start_step}); nothing to run.")
        return

    # 4. Optimizer, Scheduler, EMA
    opt_name = config.get("optimizer", args.optimizer)
    optimizer = _make_optimizer(opt_name, model.named_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = mf.CosineWarmupScheduler(
        optimizer,
        max_lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        total_steps=args.steps,
    )
    ema = mf.ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    if trainer_state_loaded is not None:
        opt_state = {k[5:]: v for k, v in trainer_state_loaded.items() if k.startswith("opt::")}
        if opt_state:
            optimizer.load_state_dict(opt_state)
        if "sched_step_idx" in trainer_state_loaded:
            scheduler.step_idx = int(trainer_state_loaded["sched_step_idx"])
        if ema is not None and ema_shadow_loaded is not None:
            ema.shadow = {k: v.copy() for k, v in ema_shadow_loaded.items()}
            if "ema_updates" in trainer_state_loaded:
                ema.updates = int(trainer_state_loaded["ema_updates"])

    out_dir = Path(args.out_dir)
    best_dir = out_dir / "best"
    last_dir = out_dir / "last"

    # 5. Training Loop
    print(
        f"[Train] Running steps {start_step + 1}..{args.steps} | opt={opt_name} | "
        f"bs={args.batch_size}x{args.grad_accum} | seq={seq_len} | lr={args.lr}"
    )
    t_start = time.perf_counter()
    tokens_done = 0
    model.train()

    for step in range(start_step + 1, args.steps + 1):
        lr = scheduler.step()
        optimizer.zero_grad()
        step_loss = 0.0
        step_aux = 0.0

        for _ in range(args.grad_accum):
            x, y = dataset.sample_batch(args.batch_size, seq_len=seq_len, split="train", rng=rng)
            tokens_done += int(x.size)

            logits = model(x)
            ce_loss = mf.cross_entropy_loss(logits, y, ignore_index=IGNORE_INDEX)
            loss = ce_loss
            aux = model.aux_loss()
            if aux is not None:
                loss = loss + args.moe_aux_weight * aux
                step_aux += float(aux.data) / args.grad_accum

            if args.grad_accum > 1:
                loss = loss * (1.0 / args.grad_accum)
            loss.backward()
            step_loss += float(ce_loss.data) / args.grad_accum
            del logits, ce_loss, loss, aux

        grad_norm = mf.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)

        is_log = (step % args.log_every == 0) or (step == start_step + 1) or (step == args.steps)
        is_eval = (step % args.eval_every == 0) or (step == args.steps)
        is_save = (step % args.save_every == 0) or (step == args.steps)

        if is_log and not is_eval:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            tok_s = tokens_done / elapsed
            aux_str = f" | aux={step_aux:.4f}" if args.num_experts > 0 else ""
            print(
                f"  step {step:4d}/{args.steps} | train_loss={step_loss:.4f}{aux_str} "
                f"| gnorm={grad_norm:.2f} | lr={lr:.2e} | {tok_s:,.0f} tok/s"
            )

        if is_eval:
            val_loss, val_ppl = evaluate_clm(
                model, dataset, batch_size=args.batch_size, seq_len=seq_len, max_batches=12, ema=ema
            )
            elapsed = max(1e-6, time.perf_counter() - t_start)
            tok_s = tokens_done / elapsed
            improved = val_loss < best_val_loss
            marker = " *BEST*" if improved else ""
            print(
                f"  step {step:4d}/{args.steps} | train_loss={step_loss:.4f} | "
                f"val_loss={val_loss:.4f} | PPL={val_ppl:.2f} | lr={lr:.2e} | {tok_s:,.0f} tok/s{marker}"
            )
            if improved:
                best_val_loss = val_loss
                save_checkpoint(
                    best_dir, model, tokenizer, config,
                    ema=ema, optimizer=optimizer, scheduler=scheduler,
                    step=step, best_val_loss=best_val_loss,
                )

            if args.sample_prompt:
                sample = generate_chinese(
                    model, tokenizer,
                    prompt=args.sample_prompt,
                    max_new_tokens=args.sample_tokens,
                    temperature=0.7, top_k=30, top_p=0.9, repetition_penalty=1.1,
                    ema=ema,
                )
                print(f"    [Sample] {args.sample_prompt}{sample}")
                model.train()

        if is_save:
            save_checkpoint(
                last_dir, model, tokenizer, config,
                ema=ema, optimizer=optimizer, scheduler=scheduler,
                step=step, best_val_loss=best_val_loss,
            )

        if is_eval or is_save or (step % 10 == 0):
            gc.collect()

    total_time = time.perf_counter() - t_start
    print(
        f"[Done] Finished {args.steps} steps in {total_time:.1f}s | "
        f"best_val_loss={best_val_loss:.4f} | saved: {best_dir} & {last_dir}"
    )


# ---------------------------------------------------------------------------
# Subcommand: sft (LoRA Supervised Fine-Tuning on Chinese Q&A)
# ---------------------------------------------------------------------------

def cmd_sft(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # 1. Load base pretrained checkpoint
    print(f"[SFT] Loading base checkpoint from {args.base_ckpt} (use_ema={args.use_ema}) ...")
    model, tokenizer, config, _, _ = load_checkpoint(args.base_ckpt, use_ema=args.use_ema)
    seq_len = min(args.seq_len, int(config["max_seq_len"])) if args.seq_len else int(config["max_seq_len"])

    # 2. Load SFT JSONL dataset
    if args.data:
        sft_path = Path(args.data)
    else:
        _, sample_sft = create_sample_zh_corpus(Path(args.out_dir) / "sample_data")
        sft_path = sample_sft
        print(f"[SFT] --data omitted; using built-in Chinese sample SFT JSONL: {sft_path}")

    dataset = SFTDataset(sft_path, tokenizer=tokenizer, seq_len=seq_len, val_ratio=args.val_ratio)
    print(
        f"[SFT] Loaded {len(dataset.train_samples)} train / {len(dataset.val_samples)} val "
        f"Chinese Q&A pairs (seq_len={seq_len})"
    )

    # 3. Evaluate base model before LoRA SFT
    base_val_loss, base_val_ppl = evaluate_sft(model, dataset, batch_size=args.batch_size)
    print(f"[SFT] Base model before LoRA -> val_loss={base_val_loss:.4f}, PPL={base_val_ppl:.2f}")

    # 4. Inject LoRA adapters
    targets = tuple(t.strip() for t in args.targets.split(",") if t.strip())
    n_injected = mf.inject_lora(model, target_names=targets, rank=args.rank, alpha=args.alpha)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_trainable = sum(p.size for _, p in trainable)
    n_total = model.num_parameters()
    print(
        f"[SFT] Injected LoRA into {n_injected} layers ({targets}, rank={args.rank}, alpha={args.alpha}) | "
        f"trainable={n_trainable:,}/{n_total:,} ({100.0 * n_trainable / max(1, n_total):.2f}%)"
    )

    optimizer = mf.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scheduler = mf.CosineWarmupScheduler(
        optimizer,
        max_lr=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=max(1, args.steps // 10),
        total_steps=args.steps,
    )

    best_val_loss = float("inf")
    best_lora_state: Optional[Dict[str, np.ndarray]] = None
    t_start = time.perf_counter()
    model.train()

    for step in range(1, args.steps + 1):
        lr = scheduler.step()
        optimizer.zero_grad()

        x, y = dataset.sample_batch(args.batch_size, split="train", rng=rng)
        logits = model(x)
        loss = mf.cross_entropy_loss(logits, y, ignore_index=IGNORE_INDEX)
        loss_val = float(loss.data)
        loss.backward()
        del logits, loss
        mf.clip_grad_norm_([p for _, p in trainable], args.grad_clip)
        optimizer.step()

        if step % args.eval_every == 0 or step == args.steps or step == 1:
            val_loss, val_ppl = evaluate_sft(model, dataset, batch_size=args.batch_size)
            marker = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_lora_state = model.state_dict()
                marker = " *BEST*"
            print(
                f"  sft step {step:4d}/{args.steps} | train_loss={loss_val:.4f} | "
                f"val_loss={val_loss:.4f} | PPL={val_ppl:.2f} | lr={lr:.2e}{marker}"
            )
        if step % 10 == 0:
            gc.collect()

    # 5. Save last/ and best/ checkpoints (merging LoRA if --merge)
    sft_config = dict(config)
    sft_config["sft_base_ckpt"] = str(Path(args.base_ckpt).resolve())
    sft_config["lora"] = {
        "targets": list(targets),
        "rank": args.rank,
        "alpha": args.alpha,
        "merged": bool(args.merge),
    }

    def _finalize_and_save(target_dir: Path, state_dict: Dict[str, np.ndarray], loss_metric: float) -> Path:
        # Rebuild or load state on a temporary model if merging so we can save both last/ and best/
        if args.merge:
            tmp_cfg = dict(config)
            tmp_cfg["lora"] = {"targets": list(targets), "rank": args.rank, "alpha": args.alpha, "merged": False}
            tmp_model = build_model_from_config(tmp_cfg)
            tmp_model.load_state_dict(state_dict)
            mf.merge_and_unload_lora(tmp_model)
            saved = save_checkpoint(target_dir, tmp_model, tokenizer, sft_config, step=args.steps, best_val_loss=loss_metric)
            del tmp_model
            gc.collect()
            return saved
        model.load_state_dict(state_dict)
        return save_checkpoint(target_dir, model, tokenizer, sft_config, step=args.steps, best_val_loss=loss_metric)

    last_lora_state = model.state_dict()
    out_last = _finalize_and_save(Path(args.out_dir) / "last", last_lora_state, best_val_loss)
    if best_lora_state is not None:
        out_best = _finalize_and_save(Path(args.out_dir) / "best", best_lora_state, best_val_loss)
    else:
        out_best = out_last

    if args.merge:
        n_merged = mf.merge_and_unload_lora(model)
        print(f"[SFT] Merged & unwrapped {n_merged} LoRA layers into standalone GPTModel weights.")

    elapsed = time.perf_counter() - t_start
    print(
        f"[SFT Done] {args.steps} steps in {elapsed:.1f}s | "
        f"val_loss: {base_val_loss:.4f} -> {best_val_loss:.4f} | saved: {out_best} & {out_last}"
    )

    if args.sample_prompt:
        ans = generate_chinese(
            model, tokenizer,
            prompt=args.sample_prompt,
            max_new_tokens=80,
            temperature=0.0,
            repetition_penalty=1.1,
            chat_format=True,
        )
        print(f"  [SFT Sample]\n  用户：{args.sample_prompt}\n  助手：{ans}")


# ---------------------------------------------------------------------------
# Subcommand: generate & chat (KV-Cache Inference)
# ---------------------------------------------------------------------------

def cmd_generate(args: argparse.Namespace) -> None:
    model, tokenizer, config, _, _ = load_checkpoint(args.ckpt, use_ema=args.use_ema)
    t0 = time.perf_counter()
    reply = generate_chinese(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        chat_format=args.chat_format,
    )
    dt = time.perf_counter() - t0
    if args.chat_format:
        print(f"用户：{args.prompt}")
        print(f"助手：{reply}")
    else:
        print(f"{args.prompt}{reply}")
    print(f"\n[Info] ckpt={args.ckpt} | params={model.num_parameters():,} | time={dt:.2f}s")


def cmd_chat(args: argparse.Namespace) -> None:
    model, tokenizer, config, _, _ = load_checkpoint(args.ckpt, use_ema=args.use_ema)
    print(
        f"已加载中文模型 ({args.ckpt}, {model.num_parameters():,} params, "
        f"vocab={tokenizer.vocab_size})。输入内容开始对话，输入 exit / quit 退出。"
    )
    while True:
        try:
            prompt = input("\n用户：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        reply = generate_chinese(
            model,
            tokenizer,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            chat_format=True,
        )
        print(f"助手：{reply}")


# ---------------------------------------------------------------------------
# Subcommands: tool-data, tool-train & agent (Tool Calling)
# ---------------------------------------------------------------------------

def cmd_tool_data(args: argparse.Namespace) -> None:
    out = write_tool_dataset(args.out, num_samples=args.num_samples, seed=args.seed)
    print(f"[ToolData] Wrote {args.num_samples} synthetic tool-calling conversations to {out}")


def _extend_vocab_state(state: Dict[str, np.ndarray], new_vocab: int, seed: int) -> Dict[str, np.ndarray]:
    """Append freshly initialized rows to the (weight-tied) embedding for newly added tokens."""
    emb = state["tok_emb"]
    if emb.shape[0] >= new_vocab:
        return state
    rng = np.random.default_rng(seed)
    extra = (rng.standard_normal((new_vocab - emb.shape[0], emb.shape[1])) * 0.02).astype(emb.dtype)
    state = dict(state)
    state["tok_emb"] = np.concatenate([emb, extra], axis=0)
    return state


def _print_agent_events(events: List[Dict]) -> None:
    for ev in events:
        if ev["type"] == "tool_call":
            print(f"  [调用] {ev['raw']}")
            print(f"  [结果] {ev['result']}")
        elif ev["type"] == "error":
            print(f"  [错误] {ev['text']}")


def cmd_tool_train(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)

    # 1. Load or synthesize multi-turn tool-calling data
    if args.data:
        data_path = Path(args.data)
    else:
        data_path = write_tool_dataset(out_dir / "sample_data" / "zh_tool_sft.jsonl", args.num_samples, args.seed)
        print(f"[ToolTrain] --data omitted; synthesized {args.num_samples} conversations: {data_path}")
    records = load_chat_jsonl(data_path)
    texts = chat_texts(records)

    # 2. Tokenizer + model: extend a pretrained/SFT checkpoint, or build fresh
    if args.base_ckpt:
        print(f"[ToolTrain] Extending base checkpoint {args.base_ckpt} (use_ema={args.use_ema}) ...")
        base_model, tokenizer, base_cfg, _, _ = load_checkpoint(args.base_ckpt, use_ema=args.use_ema)
        lora_cfg = base_cfg.get("lora")
        if lora_cfg and not lora_cfg.get("merged", True):
            raise SystemExit("[ToolTrain] Base checkpoint holds unmerged LoRA; re-run sft with --merge first.")
        old_vocab = tokenizer.vocab_size
        tokenizer.add_tokens(TOOL_TOKENS)
        if isinstance(tokenizer, CharTokenizer):
            tokenizer.add_tokens(sorted({ch for t in texts for ch in t} - set(tokenizer.token_to_id)))
        config = {k: v for k, v in base_cfg.items() if k not in ("step", "best_val_loss")}
        config["vocab_size"] = tokenizer.vocab_size
        # RoPE has no learned parameters, so the context window can grow freely
        config["max_seq_len"] = max(int(base_cfg["max_seq_len"]), args.seq_len)
        config["tool_base_ckpt"] = str(Path(args.base_ckpt).resolve())
        model = build_model_from_config(config)
        model.load_state_dict(_extend_vocab_state(base_model.state_dict(), tokenizer.vocab_size, args.seed))
        del base_model
        gc.collect()
        print(
            f"[ToolTrain] vocab {old_vocab} -> {tokenizer.vocab_size}, "
            f"max_seq_len={config['max_seq_len']}, params={model.num_parameters():,}"
        )
    else:
        mf.set_default_dtype(np.float32 if args.dtype == "float32" else np.float64)
        if args.tokenizer == "char":
            tokenizer = CharTokenizer().train(texts, added_tokens=TOOL_TOKENS)
        else:
            tokenizer = BPETokenizer().train(texts, vocab_size=args.vocab_size or 1024, min_freq=2)
            tokenizer.add_tokens(TOOL_TOKENS)
        n_kv_heads = args.kv_heads if args.kv_heads else args.heads
        config = {
            "vocab_size": tokenizer.vocab_size,
            "dim": args.dim,
            "n_layers": args.layers,
            "n_heads": args.heads,
            "n_kv_heads": n_kv_heads,
            "ffn_dim": args.ffn_dim,
            "max_seq_len": args.seq_len,
            "attn_block_size": args.attn_block_size,
            "dtype": args.dtype,
            "optimizer": args.optimizer,
            "tokenizer_type": tokenizer.tokenizer_type,
        }
        model = build_model_from_config(config)
        print(
            f"[ToolTrain] GPTModel(vocab={tokenizer.vocab_size}, dim={args.dim}, layers={args.layers}, "
            f"heads={args.heads}, kv_heads={n_kv_heads}, ffn={args.ffn_dim}, seq={args.seq_len}) "
            f"-> {model.num_parameters():,} params"
        )
    config["chat_template"] = "tool_v1"
    config["tool_names"] = ALL_TOOL_NAMES

    # 3. Dataset with per-segment loss masks
    seq_len = int(config["max_seq_len"])
    dataset = ChatSFTDataset(data_path, tokenizer, seq_len=seq_len, val_ratio=args.val_ratio)
    print(
        f"[ToolTrain] {len(dataset.train_samples)} train / {len(dataset.val_samples)} val conversations | "
        f"longest={dataset.max_len} tokens | dropped(>{seq_len})={dataset.num_dropped}"
    )

    optimizer = _make_optimizer(args.optimizer, model.named_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = mf.CosineWarmupScheduler(
        optimizer, max_lr=args.lr, min_lr=args.lr * 0.1, warmup_steps=args.warmup_steps, total_steps=args.steps
    )
    ema = mf.ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    def _val_loss() -> float:
        losses: List[float] = []

        def _run() -> None:
            with mf.no_grad():
                for i, (x, y) in enumerate(dataset.iter_val_batches(args.batch_size)):
                    if i >= args.val_batches:
                        break
                    losses.append(float(mf.cross_entropy_loss(model(x), y, ignore_index=IGNORE_INDEX).data))

        model.eval()
        if ema is not None:
            with ema.apply_to(model):
                _run()
        else:
            _run()
        model.train()
        return float(np.mean(losses))

    # 4. Training loop
    best_val_loss = float("inf")
    best_dir, last_dir = out_dir / "best", out_dir / "last"
    print(f"[ToolTrain] steps={args.steps} | opt={args.optimizer} | bs={args.batch_size} | lr={args.lr}")
    t_start = time.perf_counter()
    tokens_done = 0
    model.train()

    for step in range(1, args.steps + 1):
        lr = scheduler.step()
        optimizer.zero_grad()
        x, y = dataset.sample_batch(args.batch_size, split="train", rng=rng)
        tokens_done += int(x.size)
        loss = mf.cross_entropy_loss(model(x), y, ignore_index=IGNORE_INDEX)
        loss_val = float(loss.data)
        loss.backward()
        del loss
        grad_norm = mf.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)

        is_eval = (step % args.eval_every == 0) or (step == args.steps)
        if step % args.log_every == 0 or step == 1 or is_eval:
            tok_s = tokens_done / max(1e-6, time.perf_counter() - t_start)
            line = f"  step {step:4d}/{args.steps} | train_loss={loss_val:.4f} | gnorm={grad_norm:.2f} | lr={lr:.2e}"
            if is_eval:
                val_loss = _val_loss()
                marker = ""
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(best_dir, model, tokenizer, config, ema=ema, step=step, best_val_loss=best_val_loss)
                    marker = " *BEST*"
                line += f" | val_loss={val_loss:.4f}{marker}"
            print(f"{line} | {tok_s:,.0f} tok/s")

            if is_eval and args.sample_prompt:
                history = [
                    {"role": "system", "content": format_system_prompt(ALL_TOOL_NAMES)},
                    {"role": "user", "content": args.sample_prompt},
                ]
                if ema is not None:
                    with ema.apply_to(model):
                        answer, events = run_agent(model, tokenizer, history, ALL_TOOL_NAMES, max_rounds=2)
                else:
                    answer, events = run_agent(model, tokenizer, history, ALL_TOOL_NAMES, max_rounds=2)
                print(f"    [Sample] 用户：{args.sample_prompt}")
                _print_agent_events(events)
                print(f"    [Sample] 助手：{answer}")
                model.train()

        if step % 10 == 0:
            gc.collect()

    save_checkpoint(last_dir, model, tokenizer, config, ema=ema, step=args.steps, best_val_loss=best_val_loss)
    print(
        f"[ToolTrain Done] {args.steps} steps in {time.perf_counter() - t_start:.1f}s | "
        f"best_val_loss={best_val_loss:.4f} | saved: {best_dir} & {last_dir}"
    )

    # 5. End-to-end agent evaluation on held-out conversations with real tool execution
    if args.eval_agent_samples > 0:
        best_model, best_tok, _, _, _ = load_checkpoint(best_dir, use_ema=True)
        metrics = evaluate_tool_agent(best_model, best_tok, dataset.val_records, max_samples=args.eval_agent_samples)
        print(
            f"[ToolEval] best/ on {int(metrics['n'])} held-out conversations | "
            f"tool_select_acc={metrics['tool_select_acc']:.1%} | json_valid={metrics['json_valid']:.1%} | "
            f"answer_grounded={metrics['answer_grounded']:.1%}"
        )


def cmd_agent(args: argparse.Namespace) -> None:
    model, tokenizer, config, _, _ = load_checkpoint(args.ckpt, use_ema=args.use_ema)
    if not tokenizer.has_tool_tokens():
        raise SystemExit(f"{args.ckpt} 不含工具调用 token，请先用 tool-train 训练。")
    if args.tools is None:
        tools = list(config.get("tool_names", ALL_TOOL_NAMES))
    else:
        tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    unknown = [t for t in tools if t not in TOOLS]
    if unknown:
        raise SystemExit(f"未知工具：{unknown}（可选：{ALL_TOOL_NAMES}）")
    system = {"role": "system", "content": format_system_prompt(tools)}
    max_ctx = int(config["max_seq_len"])

    def _ask(history: List[Dict], question: str) -> None:
        history.append({"role": "user", "content": question})
        # Drop the oldest exchanges (keeping the system prompt) until the prompt fits
        while len(encode_chat(history, tokenizer, add_generation_prompt=True)[0]) + args.max_new_tokens > max_ctx:
            user_idx = [i for i, m in enumerate(history) if m["role"] == "user"]
            if len(user_idx) < 2:
                break
            del history[user_idx[0] : user_idx[1]]
        answer, events = run_agent(
            model, tokenizer, history, tools,
            max_rounds=args.max_rounds,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            constrain=not args.no_constrain,
        )
        _print_agent_events(events)
        print(f"助手：{answer}")

    if args.prompt:
        print(f"用户：{args.prompt}")
        _ask([system], args.prompt)
        return

    print(
        f"已加载工具调用模型 ({args.ckpt}, {model.num_parameters():,} params)。可用工具：{tools or '无'}\n"
        f"输入内容开始对话；clear 清空历史；exit / quit 退出。"
    )
    history: List[Dict] = [system]
    while True:
        try:
            question = input("\n用户：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        if question.lower() == "clear":
            history = [system]
            print("（已清空对话历史）")
            continue
        _ask(history, question)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MicroForge Chinese Language Model Training, LoRA SFT & KV-Cache Inference CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- train ---
    p_train = sub.add_parser("train", help="Pretrain (or --resume) a Chinese GPT language model")
    p_train.add_argument("--data", type=str, default=None, help="Path to Chinese .txt file or directory of .txt files")
    p_train.add_argument("--out-dir", type=str, default=str(_OUT_DIR / "zh_lm_ckpt"), help="Output checkpoint root dir")
    p_train.add_argument("--resume", type=str, default=None, help="Checkpoint dir to resume from (e.g. .../last)")
    p_train.add_argument("--tokenizer", choices=["char", "bpe"], default="char", help="Tokenizer type (default: char)")
    p_train.add_argument("--vocab-size", type=int, default=0, help="Max vocab size (0 = all chars for char; 1024 for bpe)")
    p_train.add_argument("--min-freq", type=int, default=1, help="Minimum token frequency")
    p_train.add_argument("--dim", type=int, default=128, help="Model embedding dimension")
    p_train.add_argument("--layers", type=int, default=4, help="Number of Transformer blocks")
    p_train.add_argument("--heads", type=int, default=4, help="Number of query attention heads")
    p_train.add_argument("--kv-heads", type=int, default=2, help="Number of KV heads for GQA (0 = same as --heads)")
    p_train.add_argument("--ffn-dim", type=int, default=256, help="SwiGLU / MoE hidden dimension")
    p_train.add_argument("--seq-len", type=int, default=96, help="Context sequence length")
    p_train.add_argument("--attn-block-size", type=int, default=16, help="FlashAttention-2 tile size")
    p_train.add_argument("--num-experts", type=int, default=0, help="MoE expert count (0 = dense SwiGLU)")
    p_train.add_argument("--moe-top-k", type=int, default=2, help="MoE Top-K experts per token")
    p_train.add_argument("--moe-aux-weight", type=float, default=0.02, help="MoE Switch load-balancing loss weight")
    p_train.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing")
    p_train.add_argument("--dtype", choices=["float32", "float64"], default="float32", help="Compute dtype")
    p_train.add_argument("--optimizer", choices=["muon", "adamw"], default="muon", help="Optimizer (default: muon)")
    p_train.add_argument("--lr", type=float, default=4e-3, help="Peak learning rate")
    p_train.add_argument("--min-lr", type=float, default=4e-4, help="Minimum cosine learning rate")
    p_train.add_argument("--weight-decay", type=float, default=0.01, help="Decoupled weight decay")
    p_train.add_argument("--warmup-steps", type=int, default=20, help="Linear warmup steps")
    p_train.add_argument("--steps", type=int, default=200, help="Total training steps")
    p_train.add_argument("--batch-size", type=int, default=16, help="Micro-batch size")
    p_train.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    p_train.add_argument("--grad-clip", type=float, default=1.0, help="Max global grad norm")
    p_train.add_argument("--ema-decay", type=float, default=0.98, help="ModelEMA decay (0 disables EMA)")
    p_train.add_argument("--val-ratio", type=float, default=0.1, help="Validation split fraction")
    p_train.add_argument("--log-every", type=int, default=20, help="Print train loss every N steps")
    p_train.add_argument("--eval-every", type=int, default=50, help="Evaluate val_loss/PPL & sample every N steps")
    p_train.add_argument("--save-every", type=int, default=100, help="Save last/ checkpoint every N steps")
    p_train.add_argument("--sample-prompt", type=str, default="人工智能是", help="Chinese prompt previewed at eval")
    p_train.add_argument("--sample-tokens", type=int, default=48, help="Tokens generated for eval preview")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed")
    p_train.set_defaults(func=cmd_train)

    # --- sft ---
    p_sft = sub.add_parser("sft", help="LoRA supervised fine-tuning on Chinese Q&A JSONL")
    p_sft.add_argument("--base-ckpt", type=str, required=True, help="Pretrained checkpoint dir (e.g. .../best)")
    p_sft.add_argument("--data", type=str, default=None, help="Path to Chinese SFT .jsonl file")
    p_sft.add_argument("--out-dir", type=str, default=str(_OUT_DIR / "zh_lm_sft"), help="Output SFT checkpoint dir")
    p_sft.add_argument("--use-ema", action="store_true", default=True, help="Start SFT from EMA weights if available")
    p_sft.add_argument("--no-use-ema", action="store_false", dest="use_ema")
    p_sft.add_argument("--targets", type=str, default="wq,wk,wv,wo", help="Comma-separated Linear attr names for LoRA")
    p_sft.add_argument("--rank", type=int, default=8, help="LoRA rank r")
    p_sft.add_argument("--alpha", type=float, default=16.0, help="LoRA scaling alpha")
    p_sft.add_argument("--steps", type=int, default=120, help="SFT training steps")
    p_sft.add_argument("--batch-size", type=int, default=8, help="SFT batch size")
    p_sft.add_argument("--seq-len", type=int, default=0, help="SFT sequence length (0 = base max_seq_len)")
    p_sft.add_argument("--lr", type=float, default=3e-3, help="LoRA peak learning rate")
    p_sft.add_argument("--grad-clip", type=float, default=1.0, help="Max global grad norm")
    p_sft.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction")
    p_sft.add_argument("--eval-every", type=int, default=20, help="Evaluate SFT val_loss every N steps")
    p_sft.add_argument("--merge", action="store_true", default=True, help="Merge LoRA back into standalone weights")
    p_sft.add_argument("--no-merge", action="store_false", dest="merge", help="Keep unmerged LoRA wrapper in checkpoint")
    p_sft.add_argument("--sample-prompt", type=str, default="什么是深度学习？", help="Test question after SFT")
    p_sft.add_argument("--seed", type=int, default=42, help="Random seed")
    p_sft.set_defaults(func=cmd_sft)

    # --- generate ---
    p_gen = sub.add_parser("generate", help="Generate Chinese text from a saved checkpoint")
    p_gen.add_argument("--ckpt", type=str, required=True, help="Saved checkpoint directory")
    p_gen.add_argument("--prompt", type=str, required=True, help="Chinese input prompt")
    p_gen.add_argument("--max-new-tokens", type=int, default=80, help="Max tokens to generate")
    p_gen.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (0 = greedy)")
    p_gen.add_argument("--top-k", type=int, default=40, help="Top-k sampling filter")
    p_gen.add_argument("--top-p", type=float, default=0.9, help="Nucleus top-p filter")
    p_gen.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty (>1 reduces loops)")
    p_gen.add_argument("--use-ema", action="store_true", default=True, help="Use EMA weights if present")
    p_gen.add_argument("--no-use-ema", action="store_false", dest="use_ema")
    p_gen.add_argument("--chat-format", action="store_true", help="Wrap prompt in '用户：...\\n助手：' chat template")
    p_gen.set_defaults(func=cmd_generate)

    # --- chat ---
    p_chat = sub.add_parser("chat", help="Interactive Chinese chat REPL with a saved checkpoint")
    p_chat.add_argument("--ckpt", type=str, required=True, help="Saved checkpoint directory")
    p_chat.add_argument("--max-new-tokens", type=int, default=96)
    p_chat.add_argument("--temperature", type=float, default=0.6)
    p_chat.add_argument("--top-k", type=int, default=40)
    p_chat.add_argument("--top-p", type=float, default=0.9)
    p_chat.add_argument("--repetition-penalty", type=float, default=1.12)
    p_chat.add_argument("--use-ema", action="store_true", default=True)
    p_chat.add_argument("--no-use-ema", action="store_false", dest="use_ema")
    p_chat.set_defaults(func=cmd_chat)

    # --- tool-data ---
    p_td = sub.add_parser("tool-data", help="Synthesize multi-turn tool-calling SFT data (JSONL)")
    p_td.add_argument("--out", type=str, default=str(_OUT_DIR / "data" / "zh_tool_sft.jsonl"), help="Output JSONL path")
    p_td.add_argument("--num-samples", type=int, default=6000, help="Number of conversations")
    p_td.add_argument("--seed", type=int, default=42, help="Random seed")
    p_td.set_defaults(func=cmd_tool_data)

    # --- tool-train ---
    p_tt = sub.add_parser("tool-train", help="Train tool calling (from scratch or extending --base-ckpt)")
    p_tt.add_argument("--data", type=str, default=None, help="Tool-calling chat JSONL (omit to synthesize)")
    p_tt.add_argument("--num-samples", type=int, default=6000, help="Conversations to synthesize if --data omitted")
    p_tt.add_argument("--out-dir", type=str, default=str(_OUT_DIR / "zh_tool_ckpt"), help="Output checkpoint root dir")
    p_tt.add_argument("--base-ckpt", type=str, default=None, help="Optional pretrained/SFT checkpoint to extend")
    p_tt.add_argument("--use-ema", action="store_true", default=True, help="Start from base EMA weights if available")
    p_tt.add_argument("--no-use-ema", action="store_false", dest="use_ema")
    p_tt.add_argument("--tokenizer", choices=["char", "bpe"], default="char", help="Tokenizer type when training fresh")
    p_tt.add_argument("--vocab-size", type=int, default=0, help="BPE vocab size when training fresh (0 = 1024)")
    p_tt.add_argument("--dim", type=int, default=128, help="Model embedding dimension")
    p_tt.add_argument("--layers", type=int, default=4, help="Number of Transformer blocks")
    p_tt.add_argument("--heads", type=int, default=4, help="Number of query attention heads")
    p_tt.add_argument("--kv-heads", type=int, default=2, help="Number of KV heads for GQA (0 = same as --heads)")
    p_tt.add_argument("--ffn-dim", type=int, default=256, help="SwiGLU hidden dimension")
    p_tt.add_argument("--seq-len", type=int, default=256, help="Context length (tool traces need >= 256)")
    p_tt.add_argument("--attn-block-size", type=int, default=16, help="FlashAttention-2 tile size")
    p_tt.add_argument("--dtype", choices=["float32", "float64"], default="float32", help="Compute dtype")
    p_tt.add_argument("--optimizer", choices=["muon", "adamw"], default="muon", help="Optimizer")
    p_tt.add_argument("--lr", type=float, default=4e-3, help="Peak learning rate (use ~1e-3 with --base-ckpt)")
    p_tt.add_argument("--weight-decay", type=float, default=0.01, help="Decoupled weight decay")
    p_tt.add_argument("--warmup-steps", type=int, default=50, help="Linear warmup steps")
    p_tt.add_argument("--steps", type=int, default=1500, help="Training steps")
    p_tt.add_argument("--batch-size", type=int, default=16, help="Batch size")
    p_tt.add_argument("--grad-clip", type=float, default=1.0, help="Max global grad norm")
    p_tt.add_argument("--ema-decay", type=float, default=0.98, help="ModelEMA decay (0 disables EMA)")
    p_tt.add_argument("--val-ratio", type=float, default=0.05, help="Validation split fraction")
    p_tt.add_argument("--val-batches", type=int, default=6, help="Validation batches per eval")
    p_tt.add_argument("--log-every", type=int, default=25, help="Print train loss every N steps")
    p_tt.add_argument("--eval-every", type=int, default=250, help="Evaluate & run a sample agent turn every N steps")
    p_tt.add_argument("--sample-prompt", type=str, default="12乘以7再加5是多少？", help="Agent preview question")
    p_tt.add_argument("--eval-agent-samples", type=int, default=60, help="Held-out conversations for final agent eval")
    p_tt.add_argument("--seed", type=int, default=42, help="Random seed")
    p_tt.set_defaults(func=cmd_tool_train)

    # --- agent ---
    p_ag = sub.add_parser("agent", help="Run the tool-calling agent loop (single prompt or interactive)")
    p_ag.add_argument("--ckpt", type=str, required=True, help="Tool-trained checkpoint directory")
    p_ag.add_argument("--prompt", type=str, default=None, help="Single question (omit for interactive REPL)")
    p_ag.add_argument("--tools", type=str, default=None, help="Comma-separated tools to expose (default: all; '' = none)")
    p_ag.add_argument("--max-rounds", type=int, default=4, help="Max tool calls per user turn")
    p_ag.add_argument("--max-new-tokens", type=int, default=96, help="Max tokens per generation round")
    p_ag.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    p_ag.add_argument("--top-k", type=int, default=0)
    p_ag.add_argument("--top-p", type=float, default=1.0)
    p_ag.add_argument("--no-constrain", action="store_true", help="Disable tool-name constrained decoding")
    p_ag.add_argument("--use-ema", action="store_true", default=True)
    p_ag.add_argument("--no-use-ema", action="store_false", dest="use_ema")
    p_ag.set_defaults(func=cmd_agent)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

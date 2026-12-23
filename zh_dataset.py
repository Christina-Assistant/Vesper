"""
zh_dataset.py - Chinese Pretraining & SFT Datasets for MicroForge
==================================================================
Provides:
  - read_text_corpus(path): Loads a single .txt file or a directory of .txt files
    with UTF-8 / UTF-8-SIG / GB18030 automatic fallback.
  - TextDataset: Causal LM pretraining dataset with train/val split and batch sampling.
  - SFTDataset: Chinese instruction/chat JSONL dataset that masks prompt tokens with
    ignore_index=-100 so cross-entropy trains strictly on the assistant response.
  - format_chat_prompt(prompt): Shared chat template used by SFT, generate, and chat.
  - create_sample_zh_corpus(data_dir): Writes built-in Chinese pretraining & SFT sample
    files for immediate out-of-the-box training and verification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from zh_tokenizer import (
    ASSIST_TOKEN,
    BaseTokenizer,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SEP_ID,
    SYS_TOKEN,
    TOOL_CALL_END_TOKEN,
    TOOL_CALL_TOKEN,
    TOOL_RESULT_END_TOKEN,
    TOOL_RESULT_TOKEN,
    USER_TOKEN,
)


IGNORE_INDEX = -100


def format_chat_prompt(prompt: str) -> str:
    """Canonical Chinese single-turn chat prompt format shared by SFT and inference."""
    return f"用户：{prompt.strip()}\n助手："


# ---------------------------------------------------------------------------
# Multi-turn Tool-Calling Chat Template
# ---------------------------------------------------------------------------
#
#   <BOS><SYS>可用工具：...<USER>12乘以7是多少？
#   <ASSIST><TOOL_CALL>{"name":"calc","arguments":{"expr":"12*7"}}</TOOL_CALL>
#   <TOOL_RESULT>84</TOOL_RESULT>
#   <ASSIST>计算结果是 84。<EOS>
#
# Only assistant-authored spans (answer text, <TOOL_CALL>...</TOOL_CALL>, <EOS>) are
# trained; system / user / tool-result spans and role markers are masked, because the
# model must read them but never learn to fabricate them. Role markers are emitted as
# single IDs and message content is encoded as plain text, so a user typing the literal
# string "<TOOL_CALL>" can never forge a marker.

def format_tool_call(call: Dict) -> str:
    """Canonical compact JSON for a tool call: {"name":...,"arguments":{...}}."""
    payload = {"name": call["name"], "arguments": call.get("arguments") or {}}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def encode_chat(
    messages: Sequence[Dict],
    tokenizer: BaseTokenizer,
    add_generation_prompt: bool = False,
) -> Tuple[List[int], List[bool]]:
    """
    Render a message list to token IDs plus a per-token `trainable` mask.

    Message shapes:
      {"role": "system" | "user", "content": str}
      {"role": "assistant", "content": str}                     -> final answer, ends with <EOS>
      {"role": "assistant", "tool_call": {"name", "arguments"}}  -> stops at </TOOL_CALL>
      {"role": "tool", "content": str}                          -> tool execution result
    """
    ids: List[int] = [BOS_ID]
    mask: List[bool] = [False]

    def mark(token: str, train: bool = False) -> None:
        ids.append(tokenizer.added_token_id(token))
        mask.append(train)

    def text(s: str, train: bool) -> None:
        seg = tokenizer.encode(s, add_bos=False, add_eos=False)
        ids.extend(seg)
        mask.extend([train] * len(seg))

    for m in messages:
        role = m["role"]
        if role == "system":
            mark(SYS_TOKEN)
            text(str(m["content"]).strip(), False)
        elif role == "user":
            mark(USER_TOKEN)
            text(str(m["content"]).strip(), False)
        elif role == "assistant":
            mark(ASSIST_TOKEN)
            content = str(m.get("content") or "").strip()
            if content:
                text(content, True)
            if m.get("tool_call") is not None:
                mark(TOOL_CALL_TOKEN, True)
                text(format_tool_call(m["tool_call"]), True)
                mark(TOOL_CALL_END_TOKEN, True)
            else:
                ids.append(EOS_ID)
                mask.append(True)
        elif role == "tool":
            mark(TOOL_RESULT_TOKEN)
            text(str(m["content"]).strip(), False)
            mark(TOOL_RESULT_END_TOKEN)
        else:
            raise ValueError(f"Unknown chat role: {role!r}")

    if add_generation_prompt:
        mark(ASSIST_TOKEN)
    return ids, mask


def _read_text_file(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def read_text_corpus(path: Union[str, Path]) -> List[str]:
    """
    Read a single .txt file or recursively read all .txt files in a directory.
    Splits long files into non-empty paragraphs/documents separated by blank lines.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus path not found: {p}")

    files: List[Path]
    if p.is_file():
        files = [p]
    else:
        files = sorted(f for f in p.rglob("*.txt") if f.is_file())
        if not files:
            raise FileNotFoundError(f"No .txt files found under directory: {p}")

    docs: List[str] = []
    for f in files:
        raw = _read_text_file(f).replace("\r\n", "\n").strip()
        if not raw:
            continue
        parts = [seg.strip() for seg in raw.split("\n\n") if seg.strip()]
        docs.extend(parts if parts else [raw])
    return docs


class TextDataset:
    """
    Causal Language Modeling (CLM) dataset for Chinese text pretraining.
    Concatenates tokenized documents with <BOS>...<EOS> boundaries and slices
    random or sequential (x, y) windows of length `seq_len`.
    """

    def __init__(
        self,
        docs: Sequence[str],
        tokenizer: BaseTokenizer,
        val_ratio: float = 0.1,
    ):
        self.tokenizer = tokenizer
        stream: List[int] = []
        for doc in docs:
            stream.extend(tokenizer.encode(doc, add_bos=True, add_eos=True))

        if len(stream) < 16:
            raise ValueError(f"Corpus too small ({len(stream)} tokens). Provide more Chinese text.")

        tokens = np.asarray(stream, dtype=np.int64)
        split_idx = int(len(tokens) * (1.0 - val_ratio))
        split_idx = max(8, min(len(tokens) - 4, split_idx))

        self.train_tokens: np.ndarray = tokens[:split_idx]
        self.val_tokens: np.ndarray = tokens[split_idx:]
        self.total_tokens: int = len(tokens)

    def _get_split(self, split: str) -> np.ndarray:
        if split == "train":
            return self.train_tokens
        if split == "val":
            return self.val_tokens
        raise ValueError(f"Unknown split: {split!r}")

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        split: str = "train",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        data = self._get_split(split)
        eff_len = min(seq_len, len(data) - 1)
        if eff_len < 1:
            raise ValueError(f"Split {split!r} has only {len(data)} tokens; need at least 2.")

        max_start = len(data) - eff_len
        if rng is None:
            starts = np.random.randint(0, max_start, size=batch_size)
        else:
            starts = rng.integers(0, max_start, size=batch_size)

        offsets = np.arange(eff_len, dtype=np.int64)[None, :]
        idx = starts[:, None] + offsets
        x = data[idx]
        y = data[idx + 1]
        return x, y

    def iter_val_batches(
        self,
        batch_size: int,
        seq_len: int,
        max_batches: int = 16,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Deterministic non-overlapping validation slices for reproducible val_loss/PPL."""
        data = self.val_tokens
        eff_len = min(seq_len, len(data) - 1)
        if eff_len < 1:
            return
        max_start = len(data) - eff_len
        stride = max(1, eff_len // 2)
        starts = np.arange(0, max_start, stride, dtype=np.int64)
        if len(starts) == 0:
            starts = np.array([0], dtype=np.int64)

        batches = 0
        for i in range(0, len(starts), batch_size):
            if batches >= max_batches:
                break
            chunk = starts[i : i + batch_size]
            offsets = np.arange(eff_len, dtype=np.int64)[None, :]
            idx = chunk[:, None] + offsets
            yield data[idx], data[idx + 1]
            batches += 1


class SFTDataset:
    """
    Supervised Fine-Tuning (SFT) dataset for Chinese Q&A / instruction JSONL files.

    Each JSONL line supports either:
      - {"prompt": "...", "response": "..."}
      - {"instruction": "...", "input": "...", "output": "..."}

    Prompt tokens are masked with `ignore_index=-100` in targets so gradients only
    update on the assistant's response and <EOS> token.
    """

    def __init__(
        self,
        jsonl_path: Union[str, Path],
        tokenizer: BaseTokenizer,
        seq_len: int = 128,
        val_ratio: float = 0.15,
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        records = self._load_jsonl(Path(jsonl_path))
        if not records:
            raise ValueError(f"No valid SFT records found in {jsonl_path}")

        encoded: List[Tuple[np.ndarray, np.ndarray]] = []
        for prompt, response in records:
            x, y = self._encode_pair(prompt, response)
            if x is not None and y is not None:
                encoded.append((x, y))

        if not encoded:
            raise ValueError("All SFT samples were empty after tokenization/truncation.")

        n_val = max(1, int(len(encoded) * val_ratio)) if (val_ratio > 0.0 and len(encoded) >= 4) else 0
        if n_val > 0:
            self.train_samples = encoded[:-n_val]
            self.val_samples = encoded[-n_val:]
        else:
            self.train_samples = encoded
            self.val_samples = encoded

    @staticmethod
    def _load_jsonl(path: Path) -> List[Tuple[str, str]]:
        if not path.exists():
            raise FileNotFoundError(f"SFT JSONL file not found: {path}")
        records: List[Tuple[str, str]] = []
        for line in _read_text_file(path).splitlines():
            line = line.strip()
            if not line:
                continue
            obj: Dict = json.loads(line)
            if "prompt" in obj and "response" in obj:
                prompt = str(obj["prompt"])
                response = str(obj["response"])
            elif "instruction" in obj and "output" in obj:
                inst = str(obj["instruction"])
                inp = str(obj.get("input", "")).strip()
                prompt = f"{inst}\n{inp}" if inp else inst
                response = str(obj["output"])
            else:
                continue
            if prompt.strip() and response.strip():
                records.append((prompt, response))
        return records

    def _encode_pair(self, prompt: str, response: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        prompt_ids = [BOS_ID] + self.tokenizer.encode(format_chat_prompt(prompt), add_bos=False, add_eos=False)
        resp_ids = self.tokenizer.encode(response.strip(), add_bos=False, add_eos=False) + [EOS_ID]

        # Truncate prompt if needed while preserving response tokens
        max_total = self.seq_len + 1
        if len(prompt_ids) + len(resp_ids) > max_total:
            keep_resp = min(len(resp_ids), max(4, max_total // 2))
            keep_prompt = max_total - keep_resp
            prompt_ids = prompt_ids[:keep_prompt]
            resp_ids = resp_ids[:keep_resp]

        full = prompt_ids + resp_ids
        if len(full) < 2:
            return None, None

        inp = full[:-1]
        tgt = full[1:]

        # Mask everything before the first response token.
        # In `full`, response starts at index `len(prompt_ids)`.
        # In `tgt` (= full[1:]), the first response token sits at index `len(prompt_ids) - 1`.
        mask_until = max(0, len(prompt_ids) - 1)
        tgt_masked = [IGNORE_INDEX if i < mask_until else tok for i, tok in enumerate(tgt)]

        # Pad to fixed self.seq_len
        pad_len = self.seq_len - len(inp)
        if pad_len > 0:
            inp = inp + [PAD_ID] * pad_len
            tgt_masked = tgt_masked + [IGNORE_INDEX] * pad_len

        return np.asarray(inp, dtype=np.int64), np.asarray(tgt_masked, dtype=np.int64)

    def sample_batch(
        self,
        batch_size: int,
        split: str = "train",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pool = self.train_samples if split == "train" else self.val_samples
        if rng is None:
            idxs = np.random.randint(0, len(pool), size=batch_size)
        else:
            idxs = rng.integers(0, len(pool), size=batch_size)
        xs = np.stack([pool[int(i)][0] for i in idxs], axis=0)
        ys = np.stack([pool[int(i)][1] for i in idxs], axis=0)
        return xs, ys

    def iter_val_batches(self, batch_size: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        pool = self.val_samples
        for i in range(0, len(pool), batch_size):
            chunk = pool[i : i + batch_size]
            xs = np.stack([c[0] for c in chunk], axis=0)
            ys = np.stack([c[1] for c in chunk], axis=0)
            yield xs, ys


class ChatSFTDataset:
    """
    Multi-turn tool-calling SFT dataset. Each JSONL line: {"messages": [...], "meta": {...}}
    (see `encode_chat` for message shapes; "meta" is optional and only used for evaluation).

    Samples longer than `seq_len + 1` tokens are dropped rather than truncated, since a
    cut-off tool call or answer would teach the model malformed output. Batches are padded
    only to the longest sample in the batch, which keeps short Q&A steps cheap.
    """

    def __init__(
        self,
        jsonl_path: Union[str, Path],
        tokenizer: BaseTokenizer,
        seq_len: int = 256,
        val_ratio: float = 0.05,
    ):
        if not tokenizer.has_tool_tokens():
            raise ValueError("Tokenizer lacks tool marker tokens; call tokenizer.add_tokens(TOOL_TOKENS) first.")
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        records = load_chat_jsonl(jsonl_path)
        if not records:
            raise ValueError(f"No valid chat records found in {jsonl_path}")

        encoded: List[Tuple[np.ndarray, np.ndarray]] = []
        kept: List[Dict] = []
        self.num_dropped = 0
        for rec in records:
            ids, mask = encode_chat(rec["messages"], tokenizer)
            if len(ids) > seq_len + 1 or not any(mask):
                self.num_dropped += 1
                continue
            inp = np.asarray(ids[:-1], dtype=np.int64)
            tgt = np.asarray([tok if m else IGNORE_INDEX for tok, m in zip(ids[1:], mask[1:])], dtype=np.int64)
            encoded.append((inp, tgt))
            kept.append(rec)

        if not encoded:
            raise ValueError(f"All chat samples exceed seq_len={seq_len}; increase --seq-len.")

        n_val = max(1, int(len(encoded) * val_ratio)) if (val_ratio > 0.0 and len(encoded) >= 4) else 0
        if n_val > 0:
            self.train_samples, self.val_samples = encoded[:-n_val], encoded[-n_val:]
            self.val_records = kept[-n_val:]
        else:
            self.train_samples = self.val_samples = encoded
            self.val_records = kept
        self.max_len = max(len(x) for x, _ in encoded)

    @staticmethod
    def _collate(samples: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        T = max(len(x) for x, _ in samples)
        xs = np.full((len(samples), T), PAD_ID, dtype=np.int64)
        ys = np.full((len(samples), T), IGNORE_INDEX, dtype=np.int64)
        for i, (x, y) in enumerate(samples):
            xs[i, : len(x)] = x
            ys[i, : len(y)] = y
        return xs, ys

    def sample_batch(
        self,
        batch_size: int,
        split: str = "train",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pool = self.train_samples if split == "train" else self.val_samples
        if rng is None:
            idxs = np.random.randint(0, len(pool), size=batch_size)
        else:
            idxs = rng.integers(0, len(pool), size=batch_size)
        return self._collate([pool[int(i)] for i in idxs])

    def iter_val_batches(self, batch_size: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        pool = self.val_samples
        for i in range(0, len(pool), batch_size):
            yield self._collate(pool[i : i + batch_size])


def load_chat_jsonl(path: Union[str, Path]) -> List[Dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Chat JSONL file not found: {p}")
    records: List[Dict] = []
    for line in _read_text_file(p).splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj.get("messages"), list) and obj["messages"]:
            records.append(obj)
    return records


def chat_texts(records: Sequence[Dict]) -> List[str]:
    """All plain text a chat dataset will feed the tokenizer (for building a char/BPE vocab)."""
    out: List[str] = []
    for rec in records:
        for m in rec["messages"]:
            if m.get("content"):
                out.append(str(m["content"]))
            if m.get("tool_call") is not None:
                out.append(format_tool_call(m["tool_call"]))
    return out


# ---------------------------------------------------------------------------
# Built-in Chinese Sample Corpus & SFT Data (for zero-setup testing)
# ---------------------------------------------------------------------------

_SAMPLE_ZH_DOCS: List[str] = [
    "人工智能是一门研究如何让计算机模拟人类智能行为的科学。它涵盖机器学习、自然语言处理、计算机视觉与知识推理等多个方向。",
    "深度学习通过多层神经网络自动从数据中提取特征。反向传播算法利用链式法则逐层计算梯度，从而高效更新模型参数。",
    "语言模型的核心任务是根据上文预测下一个词或字符的概率分布。通过在海量中文文本上进行自回归训练，模型能够掌握语法结构与语义关联。",
    "注意力机制允许模型在生成当前词时动态关注输入序列中的关键位置。多头注意力从不同子空间并行捕捉远距离依赖关系。",
    "分组查询注意力让多个查询头共享同一组键值头，在保持表达能力的同时显著降低推理阶段的键值缓存显存占用。",
    "旋转位置编码将位置信息以复数旋转的方式注入查询与键向量中，使注意力分数自然依赖词元之间的相对距离。",
    "均方根归一化省去了均值中心化步骤，仅按向量的均方根进行缩放，在现代大语言模型中既稳定又高效。",
    "门控线性单元结合平滑激活函数能够增强前馈网络的非线性表达能力，使模型在相同参数量下获得更低的困惑度。",
    "稀疏混合专家模型在每一层设置多个专家网络，并通过路由器为每个词元仅激活最相关的前若干个专家，从而以更小计算量扩展模型容量。",
    "低秩适配技术冻结预训练权重，仅在注意力投影矩阵旁注入一对低秩矩阵进行微调，训练完成后还能无损合并回原权重。",
    "键值缓存记录历史词元的键和值矩阵，使自回归解码每一步只需计算最新词元，大幅减少重复矩阵乘法开销。",
    "余弦退火学习率调度先通过预热阶段稳定早期梯度，再沿余弦曲线平滑降低学习率，帮助模型收敛到更平坦的极小值。",
    "指数移动平均维护模型参数的滑动平均值，在验证与推理阶段往往能提供比单步权重更稳定的语言生成质量。",
    "春风拂过江南水乡，青石板路旁杨柳依依，小桥流水人家在晨雾中显得格外宁静。远处传来清脆的鸟鸣，唤醒了沉睡的古镇。",
    "夏日午后，阳光透过茂密的梧桐树叶洒下斑驳光影。蝉鸣声此起彼伏，微风带来阵阵荷花清香，让人心旷神怡。",
    "秋天的山林层林尽染，火红的枫叶与金黄的银杏交相辉映。登上山顶极目远眺，云海翻涌，天地之间一片开阔壮丽。",
    "冬夜雪花纷飞，大地披上一层洁白银装。屋内炉火正旺，一壶热茶伴着书香，窗外寒风虽烈，心中却倍感温暖安宁。",
    "中华文化源远流长，诗词歌赋记录了千百年来的山川风物与人文情怀。读万卷书，行万里路，方能开阔胸襟，增长见识。",
    "科学研究贵在坚持与求真。提出假设、设计实验、验证结论并不断修正认知，正是推动人类技术进步的根本动力。",
    "良好的软件工程注重模块化设计与清晰接口。将词元化、数据加载、模型定义与训练推理合理拆分，能显著提升代码的可维护性与扩展性。",
    "在训练中文语言模型时，高质量的语料清洗与合理的词表设计至关重要。干净连贯的文本能够让小模型也展现出流畅的语言能力。",
    "温度采样、核采样与重复惩罚共同决定了文本生成的风格。较低的温度输出更稳健准确，较高的温度则带来更丰富的创造性。",
    "梯度裁剪可以防止训练过程中的梯度爆炸问题，而梯度累积则允许在有限内存下模拟更大的有效批次大小。",
    "量化感知训练在正向传播中模拟低比特整数截断，在反向传播中利用直通估计器传递梯度，使模型能够平稳适应低精度部署。",
]

_SAMPLE_ZH_SFT: List[Dict[str, str]] = [
    {"prompt": "什么是人工智能？", "response": "人工智能是研究如何让计算机模拟人类智能行为的科学，涵盖机器学习、自然语言处理与计算机视觉等方向。"},
    {"prompt": "什么是深度学习？", "response": "深度学习通过多层神经网络自动从数据中提取特征，并利用反向传播算法高效更新模型参数。"},
    {"prompt": "语言模型的核心任务是什么？", "response": "语言模型的核心任务是根据上文预测下一个词或字符的概率分布，从而掌握语法结构与语义关联。"},
    {"prompt": "什么是注意力机制？", "response": "注意力机制允许模型在生成当前词时动态关注输入序列中的关键位置，捕捉远距离依赖关系。"},
    {"prompt": "分组查询注意力有什么优势？", "response": "分组查询注意力让多个查询头共享键值头，在保持表达能力的同时显著降低键值缓存显存占用。"},
    {"prompt": "旋转位置编码有什么作用？", "response": "旋转位置编码将位置信息注入查询与键向量中，使注意力分数自然依赖词元之间的相对距离。"},
    {"prompt": "什么是低秩适配技术？", "response": "低秩适配技术冻结预训练权重，仅训练旁路低秩矩阵，微调完成后可以无损合并回原权重。"},
    {"prompt": "键值缓存为什么能加速推理？", "response": "键值缓存保存历史词元的键和值矩阵，使自回归解码每步只需计算最新词元，避免重复计算。"},
    {"prompt": "什么是稀疏混合专家模型？", "response": "稀疏混合专家模型通过路由器为每个词元仅激活最相关的少数专家网络，以较小计算量扩展模型容量。"},
    {"prompt": "梯度裁剪和梯度累积有什么用？", "response": "梯度裁剪用于防止梯度爆炸，梯度累积则能在有限内存下模拟更大的有效批次大小。"},
    {"prompt": "请描写江南的春天。", "response": "春风拂过江南水乡，青石板路旁杨柳依依，小桥流水在晨雾中宁静秀美，远处传来清脆的鸟鸣。"},
    {"prompt": "请描写秋天的山林。", "response": "秋天的山林层林尽染，红枫与金黄银杏交相辉映，登顶远眺可见云海翻涌，开阔壮丽。"},
    {"prompt": "为什么代码要模块化拆分？", "response": "将词元化、数据加载、模型与训练逻辑清晰拆分，能显著提升代码的可维护性与扩展性。"},
    {"prompt": "如何控制文本生成的风格？", "response": "可以通过温度采样、核采样与重复惩罚调节风格：低温更稳健准确，高温更具创造性。"},
]


def create_sample_zh_corpus(data_dir: Union[str, Path]) -> Tuple[Path, Path]:
    """
    Create a built-in Chinese pretraining text file and SFT JSONL file under `data_dir`
    if they do not already exist. Returns (pretrain_txt_path, sft_jsonl_path).
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "zh_pretrain_sample.txt"
    sft_path = out_dir / "zh_sft_sample.jsonl"

    if not txt_path.exists():
        # Repeat with slight paragraph shuffling to form a comfortable ~15k-char starter corpus
        rng = np.random.default_rng(42)
        paragraphs: List[str] = []
        for rep in range(12):
            order = rng.permutation(len(_SAMPLE_ZH_DOCS)) if rep > 0 else np.arange(len(_SAMPLE_ZH_DOCS))
            for idx in order:
                paragraphs.append(_SAMPLE_ZH_DOCS[int(idx)])
        txt_path.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")

    if not sft_path.exists():
        lines = [json.dumps(item, ensure_ascii=False) for item in _SAMPLE_ZH_SFT]
        sft_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return txt_path, sft_path

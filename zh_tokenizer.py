"""
zh_tokenizer.py - Chinese-friendly Tokenizers for MicroForge
=============================================================
Provides two self-contained, pure-Python tokenizers with UTF-8 JSON persistence:
  1. CharTokenizer (default for Chinese):
       1 character = 1 token. Ideal for Chinese pretraining on small/medium corpora
       with clean character boundaries and compact vocabularies.
  2. BPETokenizer (byte-level BPE):
       Zero-OOV subword tokenizer supporting arbitrary UTF-8 Chinese/English/mixed text,
       learning frequent multi-character Chinese words (e.g. "人工智能", "深度学习").
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union


SPECIAL_TOKENS: List[str] = ["<PAD>", "<BOS>", "<EOS>", "<SEP>", "<UNK>"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SEP_ID = 3
UNK_ID = 4

# Agent / tool-calling role markers. Kept separate from SPECIAL_TOKENS so that
# BPETokenizer.BYTE_OFFSET (and every previously saved tokenizer) stays unchanged;
# they are appended to the vocab via `add_tokens` and always map to a single ID.
SYS_TOKEN = "<SYS>"
USER_TOKEN = "<USER>"
ASSIST_TOKEN = "<ASSIST>"
TOOL_CALL_TOKEN = "<TOOL_CALL>"
TOOL_CALL_END_TOKEN = "</TOOL_CALL>"
TOOL_RESULT_TOKEN = "<TOOL_RESULT>"
TOOL_RESULT_END_TOKEN = "</TOOL_RESULT>"
TOOL_TOKENS: List[str] = [
    SYS_TOKEN, USER_TOKEN, ASSIST_TOKEN,
    TOOL_CALL_TOKEN, TOOL_CALL_END_TOKEN,
    TOOL_RESULT_TOKEN, TOOL_RESULT_END_TOKEN,
]


class BaseTokenizer:
    tokenizer_type: str = "base"

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def sep_id(self) -> int:
        return SEP_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        raise NotImplementedError

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        raise NotImplementedError

    def add_tokens(self, tokens: Iterable[str]) -> int:
        """Append tokens missing from the vocab (new IDs go at the end). Returns count added."""
        raise NotImplementedError

    def added_token_id(self, token: str) -> int:
        """ID of an added marker token such as <TOOL_CALL>; raises KeyError if absent."""
        raise NotImplementedError

    def has_tool_tokens(self) -> bool:
        try:
            for tok in TOOL_TOKENS:
                self.added_token_id(tok)
        except KeyError:
            return False
        return True

    def save(self, path: Union[str, Path]) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BaseTokenizer":
        return load_tokenizer(path)


class CharTokenizer(BaseTokenizer):
    """Character-level tokenizer tailored for Chinese text."""

    tokenizer_type = "char"

    def __init__(self, id_to_token: Optional[List[str]] = None):
        if id_to_token is None:
            self.id_to_token: List[str] = list(SPECIAL_TOKENS)
        else:
            self.id_to_token = list(id_to_token)
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.id_to_token)}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def train(
        self,
        texts: Iterable[str],
        min_freq: int = 1,
        max_vocab_size: Optional[int] = None,
        added_tokens: Optional[Sequence[str]] = None,
    ) -> "CharTokenizer":
        counts: Counter = Counter()
        for text in texts:
            counts.update(text)

        added = [t for t in (added_tokens or []) if t not in SPECIAL_TOKENS]
        # Sort by frequency descending, then codepoint ascending for deterministic vocab
        candidates = [
            ch for ch, freq in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if freq >= min_freq and ch not in SPECIAL_TOKENS
        ]
        if max_vocab_size is not None:
            limit = max(0, max_vocab_size - len(SPECIAL_TOKENS) - len(added))
            candidates = candidates[:limit]

        self.id_to_token = list(SPECIAL_TOKENS) + added + candidates
        self.token_to_id = {tok: i for i, tok in enumerate(self.id_to_token)}
        return self

    def add_tokens(self, tokens: Iterable[str]) -> int:
        n = 0
        for tok in tokens:
            if tok not in self.token_to_id:
                self.token_to_id[tok] = len(self.id_to_token)
                self.id_to_token.append(tok)
                n += 1
        return n

    def added_token_id(self, token: str) -> int:
        # Multi-char entries (other than SPECIAL_TOKENS) can only come from add_tokens/added_tokens
        return self.token_to_id[token]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(BOS_ID)
        t2i = self.token_to_id
        for ch in text:
            ids.append(t2i.get(ch, UNK_ID))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        special_ids = {PAD_ID, BOS_ID, EOS_ID, SEP_ID}
        out: List[str] = []
        n = len(self.id_to_token)
        for idx in ids:
            i = int(idx)
            if skip_special and i in special_ids:
                continue
            if 0 <= i < n:
                tok = self.id_to_token[i]
                # Every multi-char entry is <UNK> or an added marker such as <TOOL_CALL>
                if skip_special and len(tok) > 1:
                    continue
                out.append(tok)
        return "".join(out)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.tokenizer_type,
            "special_tokens": SPECIAL_TOKENS,
            "id_to_token": self.id_to_token,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict) -> "CharTokenizer":
        return cls(id_to_token=data["id_to_token"])


# Pre-tokenization pattern: groups consecutive CJK runs, ASCII words, digits, whitespace, or punctuation
_BPE_PRETOK_RE = re.compile(
    r"[一-鿿]+|[A-Za-z]+|[0-9]+|\r?\n|[ \t]+|[^一-鿿A-Za-z0-9\s]+"
)


class BPETokenizer(BaseTokenizer):
    """
    Pure-Python Byte-Level BPE Tokenizer.
    - IDs 0..4: special tokens (<PAD>, <BOS>, <EOS>, <SEP>, <UNK>)
    - IDs 5..260: raw UTF-8 bytes 0..255 (guarantees zero OOV for any Chinese/Unicode text)
    - IDs 261..: learned BPE merges
    - IDs after merges: added marker tokens (e.g. <TOOL_CALL>), see `add_tokens`
    """

    tokenizer_type = "bpe"
    BYTE_OFFSET = len(SPECIAL_TOKENS)
    BASE_VOCAB_SIZE = len(SPECIAL_TOKENS) + 256

    def __init__(
        self,
        merges: Optional[List[Tuple[int, int]]] = None,
        added_tokens: Optional[List[str]] = None,
    ):
        self.merges: List[Tuple[int, int]] = list(merges) if merges else []
        self.added_tokens: List[str] = list(added_tokens) if added_tokens else []
        self._merge_ranks: Dict[Tuple[int, int], int] = {}
        self._id_to_bytes: Dict[int, bytes] = {}
        self._rebuild_tables()

    def add_tokens(self, tokens: Iterable[str]) -> int:
        n = 0
        for tok in tokens:
            if tok not in self.added_tokens:
                self.added_tokens.append(tok)
                n += 1
        return n

    def added_token_id(self, token: str) -> int:
        try:
            return self.BASE_VOCAB_SIZE + len(self.merges) + self.added_tokens.index(token)
        except ValueError:
            raise KeyError(token) from None

    def _rebuild_tables(self) -> None:
        self._id_to_bytes = {
            self.BYTE_OFFSET + b: bytes([b]) for b in range(256)
        }
        self._merge_ranks = {}
        for rank, pair in enumerate(self.merges):
            new_id = self.BASE_VOCAB_SIZE + rank
            self._merge_ranks[pair] = rank
            self._id_to_bytes[new_id] = self._id_to_bytes[pair[0]] + self._id_to_bytes[pair[1]]

    @property
    def vocab_size(self) -> int:
        return self.BASE_VOCAB_SIZE + len(self.merges) + len(self.added_tokens)

    @staticmethod
    def _apply_merge_to_seq(seq: Tuple[int, ...], pair: Tuple[int, int], new_id: int) -> Tuple[int, ...]:
        a, b = pair
        out: List[int] = []
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return tuple(out)

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 1024,
        min_freq: int = 2,
    ) -> "BPETokenizer":
        num_merges = max(0, vocab_size - self.BASE_VOCAB_SIZE)
        chunk_counts: Counter = Counter()
        for text in texts:
            for chunk in _BPE_PRETOK_RE.findall(text):
                token_seq = tuple(self.BYTE_OFFSET + b for b in chunk.encode("utf-8"))
                if token_seq:
                    chunk_counts[token_seq] += 1

        merges: List[Tuple[int, int]] = []
        for rank in range(num_merges):
            pair_counts: Counter = Counter()
            for seq, freq in chunk_counts.items():
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_freq < min_freq:
                break

            new_id = self.BASE_VOCAB_SIZE + rank
            merges.append(best_pair)
            new_chunk_counts: Counter = Counter()
            for seq, freq in chunk_counts.items():
                if len(seq) >= 2:
                    seq = self._apply_merge_to_seq(seq, best_pair, new_id)
                new_chunk_counts[seq] += freq
            chunk_counts = new_chunk_counts

        self.merges = merges
        self._rebuild_tables()
        return self

    def _encode_chunk(self, chunk: str) -> List[int]:
        ids = [self.BYTE_OFFSET + b for b in chunk.encode("utf-8")]
        if len(ids) < 2 or not self._merge_ranks:
            return ids
        ranks = self._merge_ranks
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                r = ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            new_id = self.BASE_VOCAB_SIZE + best_rank
            a, b = best_pair
            merged: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(BOS_ID)
        for chunk in _BPE_PRETOK_RE.findall(text):
            ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        buf = bytearray()
        special_ids = {PAD_ID, BOS_ID, EOS_ID, SEP_ID, UNK_ID}
        added_base = self.BASE_VOCAB_SIZE + len(self.merges)
        for idx in ids:
            i = int(idx)
            if i in special_ids:
                if not skip_special:
                    buf.extend(SPECIAL_TOKENS[i].encode("utf-8"))
                continue
            if 0 <= i - added_base < len(self.added_tokens):
                if not skip_special:
                    buf.extend(self.added_tokens[i - added_base].encode("utf-8"))
                continue
            piece = self._id_to_bytes.get(i)
            if piece is not None:
                buf.extend(piece)
        return buf.decode("utf-8", errors="replace")

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.tokenizer_type,
            "special_tokens": SPECIAL_TOKENS,
            "merges": [[a, b] for a, b in self.merges],
            "added_tokens": self.added_tokens,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict) -> "BPETokenizer":
        merges = [(int(a), int(b)) for a, b in data["merges"]]
        return cls(merges=merges, added_tokens=data.get("added_tokens", []))


def load_tokenizer(path: Union[str, Path]) -> BaseTokenizer:
    """Load either CharTokenizer or BPETokenizer from a saved JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tok_type = data.get("type", "char")
    if tok_type == "char":
        return CharTokenizer.from_dict(data)
    if tok_type == "bpe":
        return BPETokenizer.from_dict(data)
    raise ValueError(f"Unknown tokenizer type: {tok_type!r}")

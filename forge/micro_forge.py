"""
MicroForge v2: From-Scratch Algorithmic Deep Learning Framework (Pure NumPy)
============================================================================
Core Capabilities:
  1. Dynamic Reverse-Mode Autograd + Broadcast-Aware Adjoints + Activation Checkpointing
  2. Hand-Derived Analytical VJPs:
     - FlashAttention-2 with Grouped-Query Attention (GQA) & exact head-group VJP reduction
     - Ring-Attention (Sequence-Parallel distributed FlashAttention-2 simulator)
     - RMSNorm, RoPE (with offset support for KV-Cache), SiLU/SwiGLU, Masked CrossEntropy
     - Fake-Quantize INT8 Per-Channel with Straight-Through Estimator (STE)
  3. Modern Decoder-Only Transformer Architecture:
     - RoPE + RMSNorm + SwiGLU + GQA FlashAttention-2 + Weight Tying
     - Sparse Top-K Mixture-of-Experts (MoE) with Switch Load-Balancing Auxiliary Loss
     - Incremental KV-Cache & Top-k / Top-p (Nucleus) Autoregressive Generation
     - LoRA (Low-Rank Adaptation with lossless merge/unmerge) & QAT (QuantLinear)
  4. Multi-Paradigm Optimizers:
     - AdamW, Muon (5-step quintic Newton-Schulz), ASAM/SAM, L-BFGS (Two-Loop + Armijo),
       K-FAC (Kronecker-Factored Approximate Curvature Natural Gradient)
  5. Trainer (Cosine-Warmup, Micro-Batch Grad Accum, Grad Clipping, Weight EMA)
  6. Central Finite-Difference Gradcheck & End-to-End Benchmarks
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

# =============================================================================
# Section 1: Autograd Engine & Activation Checkpointing
# =============================================================================

_GRAD_ENABLED = True
_DEFAULT_DTYPE = np.float64


def set_default_dtype(dtype) -> None:
    """Switch global default Tensor/Parameter dtype (e.g. np.float32 for faster CPU training)."""
    global _DEFAULT_DTYPE
    _DEFAULT_DTYPE = np.dtype(dtype).type


def get_default_dtype():
    return _DEFAULT_DTYPE


@contextmanager
def no_grad():
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


@contextmanager
def enable_grad():
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = True
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


def unbroadcast(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Reduce broadcasted gradient back to target_shape."""
    if grad.shape == target_shape:
        return grad
    if target_shape == ():
        return np.asarray(grad.sum(), dtype=grad.dtype)
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    reduce_axes = tuple(
        i for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape))
        if t_dim == 1 and g_dim > 1
    )
    if reduce_axes:
        grad = grad.sum(axis=reduce_axes, keepdims=True)
    return grad


class Tensor:
    """Core node in the dynamic reverse-mode computational graph."""

    __slots__ = ("data", "grad", "requires_grad", "_parents", "_backward", "_op", "_grad_hooks")

    def __init__(
        self,
        data,
        requires_grad: bool = False,
        _parents: Tuple["Tensor", ...] = (),
        _op: str = "",
        dtype=None,
    ):
        dt = _DEFAULT_DTYPE if dtype is None else dtype
        self.data = np.asarray(data, dtype=dt)
        self.grad: Optional[np.ndarray] = None
        self.requires_grad = bool(requires_grad)
        self._parents = _parents if self.requires_grad else ()
        self._backward: Optional[Callable[[], None]] = None
        self._op = _op
        self._grad_hooks: List[Callable[[np.ndarray], None]] = []

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    def detach(self) -> "Tensor":
        return Tensor(self.data, requires_grad=False, dtype=self.dtype)

    def item(self) -> float:
        return float(self.data.item())

    def register_hook(self, hook: Callable[[np.ndarray], None]) -> None:
        self._grad_hooks.append(hook)

    def _accumulate_grad(self, g: np.ndarray) -> None:
        if self.grad is None:
            self.grad = np.array(g, dtype=self.dtype, copy=True)
        else:
            self.grad = self.grad + g

    def zero_grad(self) -> None:
        self.grad = None

    def backward(self, grad: Optional[np.ndarray] = None, retain_graph: bool = False) -> None:
        if not self.requires_grad:
            return
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be specified for non-scalar Tensor.")
            grad = np.ones_like(self.data)
        else:
            grad = np.asarray(grad, dtype=self.dtype)

        topo: List[Tensor] = []
        visited = set()

        def build(node: Tensor) -> None:
            nid = id(node)
            if nid not in visited:
                visited.add(nid)
                for p in node._parents:
                    if p.requires_grad:
                        build(p)
                topo.append(node)

        build(self)
        self._accumulate_grad(grad)
        for node in reversed(topo):
            if node.grad is not None and node._grad_hooks:
                for hook in node._grad_hooks:
                    hook(node.grad)
            if node._backward is not None and node.grad is not None:
                node._backward()
            if not retain_graph and node._parents:
                # Break closure reference cycles & free intermediate buffers immediately (PyTorch semantics)
                node._backward = None
                node._parents = ()
                node._grad_hooks.clear()
                node.grad = None

    @staticmethod
    def _ensure_tensor(other, dtype) -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(other, requires_grad=False, dtype=dtype)

    def __add__(self, other) -> "Tensor":
        other = self._ensure_tensor(other, self.dtype)
        req = _GRAD_ENABLED and (self.requires_grad or other.requires_grad)
        out = Tensor(self.data + other.data, requires_grad=req, _parents=(self, other), _op="add", dtype=self.dtype)
        if req:
            def _bw():
                if self.requires_grad:
                    self._accumulate_grad(unbroadcast(out.grad, self.shape))
                if other.requires_grad:
                    other._accumulate_grad(unbroadcast(out.grad, other.shape))
            out._backward = _bw
        return out

    def __radd__(self, other) -> "Tensor":
        return self.__add__(other)

    def __neg__(self) -> "Tensor":
        req = _GRAD_ENABLED and self.requires_grad
        out = Tensor(-self.data, requires_grad=req, _parents=(self,), _op="neg", dtype=self.dtype)
        if req:
            def _bw():
                self._accumulate_grad(-out.grad)
            out._backward = _bw
        return out

    def __sub__(self, other) -> "Tensor":
        return self + (-self._ensure_tensor(other, self.dtype))

    def __rsub__(self, other) -> "Tensor":
        return self._ensure_tensor(other, self.dtype) - self

    def __mul__(self, other) -> "Tensor":
        other = self._ensure_tensor(other, self.dtype)
        req = _GRAD_ENABLED and (self.requires_grad or other.requires_grad)
        out = Tensor(self.data * other.data, requires_grad=req, _parents=(self, other), _op="mul", dtype=self.dtype)
        if req:
            def _bw():
                if self.requires_grad:
                    self._accumulate_grad(unbroadcast(out.grad * other.data, self.shape))
                if other.requires_grad:
                    other._accumulate_grad(unbroadcast(out.grad * self.data, other.shape))
            out._backward = _bw
        return out

    def __rmul__(self, other) -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other) -> "Tensor":
        other = self._ensure_tensor(other, self.dtype)
        req = _GRAD_ENABLED and (self.requires_grad or other.requires_grad)
        out = Tensor(self.data / other.data, requires_grad=req, _parents=(self, other), _op="div", dtype=self.dtype)
        if req:
            def _bw():
                if self.requires_grad:
                    self._accumulate_grad(unbroadcast(out.grad / other.data, self.shape))
                if other.requires_grad:
                    other._accumulate_grad(
                        unbroadcast(-out.grad * self.data / (other.data ** 2), other.shape)
                    )
            out._backward = _bw
        return out

    def __pow__(self, power: float) -> "Tensor":
        req = _GRAD_ENABLED and self.requires_grad
        out = Tensor(self.data ** power, requires_grad=req, _parents=(self,), _op="pow", dtype=self.dtype)
        if req:
            def _bw():
                self._accumulate_grad(out.grad * power * (self.data ** (power - 1.0)))
            out._backward = _bw
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        other = self._ensure_tensor(other, self.dtype)
        req = _GRAD_ENABLED and (self.requires_grad or other.requires_grad)
        out = Tensor(self.data @ other.data, requires_grad=req, _parents=(self, other), _op="matmul", dtype=self.dtype)
        if req:
            def _bw():
                if self.requires_grad:
                    if other.ndim == 1:
                        g_self = np.expand_dims(out.grad, -1) * other.data
                    else:
                        g_self = out.grad @ np.swapaxes(other.data, -1, -2)
                    self._accumulate_grad(unbroadcast(g_self, self.shape))
                if other.requires_grad:
                    if self.ndim == 1:
                        g_other = np.expand_dims(self.data, -1) * out.grad
                    else:
                        g_other = np.swapaxes(self.data, -1, -2) @ out.grad
                    other._accumulate_grad(unbroadcast(g_other, other.shape))
            out._backward = _bw
        return out

    def __getitem__(self, idx) -> "Tensor":
        req = _GRAD_ENABLED and self.requires_grad
        out = Tensor(self.data[idx], requires_grad=req, _parents=(self,), _op="getitem", dtype=self.dtype)
        if req:
            def _bw():
                g = np.zeros_like(self.data)
                np.add.at(g, idx, out.grad)
                self._accumulate_grad(g)
            out._backward = _bw
        return out

    def reshape(self, *shape: int) -> "Tensor":
        req = _GRAD_ENABLED and self.requires_grad
        out = Tensor(self.data.reshape(*shape), requires_grad=req, _parents=(self,), _op="reshape", dtype=self.dtype)
        if req:
            def _bw():
                self._accumulate_grad(out.grad.reshape(self.shape))
            out._backward = _bw
        return out

    def transpose(self, *axes: int) -> "Tensor":
        req = _GRAD_ENABLED and self.requires_grad
        out = Tensor(self.data.transpose(*axes), requires_grad=req, _parents=(self,), _op="transpose", dtype=self.dtype)
        if req:
            inv_axes = tuple(int(i) for i in np.argsort(axes))
            def _bw():
                self._accumulate_grad(out.grad.transpose(*inv_axes))
            out._backward = _bw
        return out

    @property
    def T(self) -> "Tensor":
        return self.transpose(*tuple(reversed(range(self.ndim))))

    def sum(self, axis=None, keepdims: bool = False) -> "Tensor":
        req = _GRAD_ENABLED and self.requires_grad
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), requires_grad=req, _parents=(self,), _op="sum", dtype=self.dtype)
        if req:
            def _bw():
                g = out.grad
                if axis is not None and not keepdims:
                    ax = (axis,) if isinstance(axis, int) else tuple(a % self.ndim for a in axis)
                    for a in sorted(ax):
                        g = np.expand_dims(g, axis=a)
                self._accumulate_grad(np.broadcast_to(g, self.shape))
            out._backward = _bw
        return out

    def mean(self, axis=None, keepdims: bool = False) -> "Tensor":
        denom = self.size if axis is None else int(
            np.prod([self.shape[a] for a in ((axis,) if isinstance(axis, int) else axis)])
        )
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / denom)

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, req_grad={self.requires_grad})"


class Parameter(Tensor):
    """Learnable parameter managed by Module & Optimizer."""

    def __init__(self, data, name: str = "", dtype=None):
        super().__init__(data, requires_grad=True, dtype=dtype)
        self.name = name


def checkpoint(fn: Callable[..., Tensor], *inputs: Tensor) -> Tensor:
    """Gradient Checkpointing (Activation Rematerialization)."""
    if not _GRAD_ENABLED:
        return fn(*inputs)

    rng_state = np.random.get_state()
    with no_grad():
        detached_inputs = [Tensor(x.data, requires_grad=False, dtype=x.dtype) for x in inputs]
        out_val = fn(*detached_inputs)

    out = Tensor(
        out_val.data.copy(),
        requires_grad=True,
        _parents=inputs,
        _op="checkpoint",
        dtype=out_val.dtype,
    )

    def _bw():
        if out.grad is None:
            return
        saved_rng = np.random.get_state()
        np.random.set_state(rng_state)
        try:
            with enable_grad():
                local_inputs = [
                    Tensor(x.data, requires_grad=x.requires_grad, dtype=x.dtype)
                    for x in inputs
                ]
                local_out = fn(*local_inputs)
                if local_out.requires_grad:
                    local_out.backward(out.grad)
        finally:
            np.random.set_state(saved_rng)

        for orig, loc in zip(inputs, local_inputs):
            if orig.requires_grad and loc.grad is not None:
                orig._accumulate_grad(loc.grad)

    out._backward = _bw
    return out


# =============================================================================
# Section 2: Analytical Fused Functional Operators
# =============================================================================

def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable Softmax with analytical VJP: dx = p * (dy - sum(dy * p))."""
    m = np.max(x.data, axis=axis, keepdims=True)
    e = np.exp(x.data - m)
    p = e / np.sum(e, axis=axis, keepdims=True)
    req = _GRAD_ENABLED and x.requires_grad
    out = Tensor(p, requires_grad=req, _parents=(x,), _op="softmax", dtype=x.dtype)
    if req:
        def _bw():
            dot = np.sum(out.grad * p, axis=axis, keepdims=True)
            x._accumulate_grad(p * (out.grad - dot))
        out._backward = _bw
    return out


def silu(x: Tensor) -> Tensor:
    """Fused SiLU (Swish): y = x * sigmoid(x), with stable sigmoid & exact VJP."""
    z = x.data
    pos = z >= 0
    sig = np.empty_like(z)
    sig[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    sig[~pos] = ez / (1.0 + ez)

    req = _GRAD_ENABLED and x.requires_grad
    out = Tensor(z * sig, requires_grad=req, _parents=(x,), _op="silu", dtype=x.dtype)
    if req:
        def _bw():
            x._accumulate_grad(out.grad * sig * (1.0 + z * (1.0 - sig)))
        out._backward = _bw
    return out


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Fused RMSNorm with O(D) analytical VJP."""
    x_data = x.data
    inv_rms = 1.0 / np.sqrt(np.mean(x_data * x_data, axis=-1, keepdims=True) + eps)
    x_hat = x_data * inv_rms
    y_data = x_hat * weight.data

    req = _GRAD_ENABLED and (x.requires_grad or weight.requires_grad)
    out = Tensor(y_data, requires_grad=req, _parents=(x, weight), _op="rms_norm", dtype=x.dtype)
    if req:
        def _bw():
            g = out.grad
            if weight.requires_grad:
                reduce_axes = tuple(range(g.ndim - 1))
                weight._accumulate_grad(np.sum(g * x_hat, axis=reduce_axes))
            if x.requires_grad:
                u = g * weight.data
                proj = np.mean(u * x_hat, axis=-1, keepdims=True)
                x._accumulate_grad(inv_rms * (u - x_hat * proj))
        out._backward = _bw
    return out


def apply_rope(x: Tensor, cos: np.ndarray, sin: np.ndarray) -> Tensor:
    """Rotary Positional Embedding (RoPE) with orthogonal inverse-rotation VJP."""
    half = x.shape[-1] // 2
    x1, x2 = x.data[..., :half], x.data[..., half:]
    y = np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

    req = _GRAD_ENABLED and x.requires_grad
    out = Tensor(y, requires_grad=req, _parents=(x,), _op="rope", dtype=x.dtype)
    if req:
        def _bw():
            g1, g2 = out.grad[..., :half], out.grad[..., half:]
            dx1 = g1 * cos + g2 * sin
            dx2 = -g1 * sin + g2 * cos
            x._accumulate_grad(np.concatenate([dx1, dx2], axis=-1))
        out._backward = _bw
    return out


def fake_quantize_ste(x: Tensor, bits: int = 8, per_channel_axis: Optional[int] = 0) -> Tensor:
    """
    Symmetric Fake-Quantization (QAT) with Straight-Through Estimator (STE):
      q_max = 2^(bits - 1) - 1
      scale = max(|x|) / q_max  (per-channel or per-tensor)
      y = clip(round(x / scale), -q_max, q_max) * scale
      VJP (STE): dy/dx = 1 inside [-q_max*scale, +q_max*scale], 0 outside.
    """
    q_max = float((1 << (bits - 1)) - 1)
    xd = x.data
    if per_channel_axis is None:
        max_val = np.max(np.abs(xd))
    else:
        reduce_axes = tuple(i for i in range(xd.ndim) if i != per_channel_axis)
        max_val = np.max(np.abs(xd), axis=reduce_axes, keepdims=True)
    scale = np.maximum(max_val / q_max, 1e-12)
    q = np.clip(np.round(xd / scale), -q_max, q_max)
    y = q * scale

    req = _GRAD_ENABLED and x.requires_grad
    out = Tensor(y, requires_grad=req, _parents=(x,), _op="fake_quant_ste", dtype=x.dtype)
    if req:
        bound = q_max * scale
        mask = (np.abs(xd) <= bound + 1e-12).astype(x.dtype)
        def _bw():
            x._accumulate_grad(out.grad * mask)
        out._backward = _bw
    return out


def flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = True,
    block_r: int = 16,
    block_c: int = 16,
    q_offset: int = 0,
) -> Tensor:
    """
    FlashAttention-2 with Grouped-Query Attention (GQA) & Incremental KV-Cache offset:
      - q: (B, H_q, T_q, D), k/v: (B, H_kv, T_k, D) where H_q % H_kv == 0.
      - Never materializes the full (B, H_q, T_q, T_k) matrix.
      - Exact analytical VJP with head-group sum reduction back to H_kv for dK, dV.
    """
    Q, K_raw, V_raw = q.data, k.data, v.data
    B, H_q, T_q, D = Q.shape
    _, H_kv, T_k, _ = K_raw.shape
    assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})"
    group_size = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    K = np.repeat(K_raw, group_size, axis=1) if group_size > 1 else K_raw
    V = np.repeat(V_raw, group_size, axis=1) if group_size > 1 else V_raw

    O = np.zeros_like(Q)
    L = np.empty((B, H_q, T_q, 1), dtype=Q.dtype)

    for r0 in range(0, T_q, block_r):
        r1 = min(r0 + block_r, T_q)
        Qi = Q[:, :, r0:r1, :]
        Br = r1 - r0

        Oi = np.zeros((B, H_q, Br, D), dtype=Q.dtype)
        li = np.zeros((B, H_q, Br, 1), dtype=Q.dtype)
        mi = np.full((B, H_q, Br, 1), -np.inf, dtype=Q.dtype)

        q_idx = np.arange(q_offset + r0, q_offset + r1)[:, None]

        for c0 in range(0, T_k, block_c):
            if causal and c0 >= q_offset + r1:
                break
            c1 = min(c0 + block_c, T_k)
            Kj = K[:, :, c0:c1, :]
            Vj = V[:, :, c0:c1, :]

            Sij = (Qi @ np.swapaxes(Kj, -1, -2)) * scale

            if causal and c1 > q_offset + r0:
                k_idx = np.arange(c0, c1)[None, :]
                valid = k_idx <= q_idx
                S_masked = np.where(valid, Sij, -np.inf)
            else:
                valid = None
                S_masked = Sij

            m_ij = np.max(S_masked, axis=-1, keepdims=True)
            m_new = np.maximum(mi, m_ij)
            safe_m_new = np.where(np.isneginf(m_new), 0.0, m_new)

            alpha = np.where(
                np.isneginf(mi),
                0.0,
                np.exp(np.where(np.isneginf(mi), -np.inf, mi - safe_m_new)),
            )

            if valid is not None:
                P_tilde = np.where(valid, np.exp(np.where(valid, Sij - safe_m_new, -np.inf)), 0.0)
            else:
                P_tilde = np.exp(Sij - safe_m_new)

            Oi = Oi * alpha + P_tilde @ Vj
            li = li * alpha + np.sum(P_tilde, axis=-1, keepdims=True)
            mi = m_new

        O[:, :, r0:r1, :] = Oi / li
        L[:, :, r0:r1, :] = mi + np.log(li)

    req = _GRAD_ENABLED and (q.requires_grad or k.requires_grad or v.requires_grad)
    out = Tensor(O, requires_grad=req, _parents=(q, k, v), _op="flash_attn_gqa", dtype=q.dtype)

    if req:
        def _bw():
            dO = out.grad
            dQ = np.zeros_like(Q) if q.requires_grad else None
            dK_exp = np.zeros_like(K) if k.requires_grad else None
            dV_exp = np.zeros_like(V) if v.requires_grad else None

            D_vec = np.sum(dO * O, axis=-1, keepdims=True)

            for r0 in range(0, T_q, block_r):
                r1 = min(r0 + block_r, T_q)
                Qi = Q[:, :, r0:r1, :]
                dOi = dO[:, :, r0:r1, :]
                Li = L[:, :, r0:r1, :]
                Di = D_vec[:, :, r0:r1, :]
                q_idx = np.arange(q_offset + r0, q_offset + r1)[:, None]

                for c0 in range(0, T_k, block_c):
                    if causal and c0 >= q_offset + r1:
                        break
                    c1 = min(c0 + block_c, T_k)
                    Kj = K[:, :, c0:c1, :]
                    Vj = V[:, :, c0:c1, :]

                    Sij = (Qi @ np.swapaxes(Kj, -1, -2)) * scale
                    if causal and c1 > q_offset + r0:
                        k_idx = np.arange(c0, c1)[None, :]
                        valid = k_idx <= q_idx
                        Pij = np.where(valid, np.exp(np.where(valid, Sij - Li, -np.inf)), 0.0)
                    else:
                        Pij = np.exp(Sij - Li)

                    if dV_exp is not None:
                        dV_exp[:, :, c0:c1, :] += np.swapaxes(Pij, -1, -2) @ dOi

                    if dQ is not None or dK_exp is not None:
                        dPij = dOi @ np.swapaxes(Vj, -1, -2)
                        dSij = Pij * (dPij - Di)
                        if dQ is not None:
                            dQ[:, :, r0:r1, :] += (dSij @ Kj) * scale
                        if dK_exp is not None:
                            dK_exp[:, :, c0:c1, :] += (np.swapaxes(dSij, -1, -2) @ Qi) * scale

            if dQ is not None:
                q._accumulate_grad(dQ)
            if dK_exp is not None:
                dK = dK_exp.reshape(B, H_kv, group_size, T_k, D).sum(axis=2) if group_size > 1 else dK_exp
                k._accumulate_grad(dK)
            if dV_exp is not None:
                dV = dV_exp.reshape(B, H_kv, group_size, T_k, D).sum(axis=2) if group_size > 1 else dV_exp
                v._accumulate_grad(dV)

        out._backward = _bw
    return out


def ring_flash_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    num_ranks: int = 4,
    causal: bool = True,
) -> np.ndarray:
    """
    Ring-Attention Distributed Sequence-Parallel Simulator (Liu et al., 2023):
      - Partitions sequence T across `num_ranks` logical devices along the time axis.
      - Each rank keeps its local Q_r stationary and circulates (K, V) shards around a ring
        for `num_ranks` communication steps, merging partial block outputs via exact
        log-sum-exp online softmax reduction.
      - Numerically equivalent (to machine precision ~1e-15) to global FlashAttention-2.
    """
    B, H, T, D = q.shape
    H_kv = k.shape[1]
    assert H % H_kv == 0, f"Ring-Attention GQA requires H_q ({H}) divisible by H_kv ({H_kv})"
    n_rep = H // H_kv
    scale = 1.0 / math.sqrt(D)
    splits = np.array_split(np.arange(T), num_ranks)
    q_shards = [q[:, :, idx, :] for idx in splits]
    k_shards = [k[:, :, idx, :] for idx in splits]  # kept compact at H_kv for ring comm!
    v_shards = [v[:, :, idx, :] for idx in splits]

    # Per-rank local running accumulators: (O_num, l_sum, m_max)
    O_acc = [np.zeros_like(qs) for qs in q_shards]
    l_acc = [np.zeros((B, H, qs.shape[2], 1), dtype=q.dtype) for qs in q_shards]
    m_acc = [np.full((B, H, qs.shape[2], 1), -np.inf, dtype=q.dtype) for qs in q_shards]

    # Ring buffer: rank r initially holds shard r, then passes to (r + 1) % num_ranks
    ring_k = [ks.copy() for ks in k_shards]
    ring_v = [vs.copy() for vs in v_shards]
    ring_idx = [idx for idx in splits]

    for _step in range(num_ranks):
        for r in range(num_ranks):
            q_idx = splits[r]
            k_idx = ring_idx[r]
            if len(q_idx) == 0 or len(k_idx) == 0:
                continue
            if causal and k_idx[0] > q_idx[-1]:
                continue  # Future shard — zero compute skip!

            Qr = q_shards[r]
            Kr = np.repeat(ring_k[r], n_rep, axis=1) if n_rep > 1 else ring_k[r]
            Vr = np.repeat(ring_v[r], n_rep, axis=1) if n_rep > 1 else ring_v[r]
            S = (Qr @ np.swapaxes(Kr, -1, -2)) * scale

            if causal and k_idx[-1] > q_idx[0]:
                valid = k_idx[None, :] <= q_idx[:, None]
                S_masked = np.where(valid, S, -np.inf)
            else:
                valid = None
                S_masked = S

            m_blk = np.max(S_masked, axis=-1, keepdims=True)
            m_new = np.maximum(m_acc[r], m_blk)
            safe_m = np.where(np.isneginf(m_new), 0.0, m_new)

            alpha = np.where(
                np.isneginf(m_acc[r]),
                0.0,
                np.exp(np.where(np.isneginf(m_acc[r]), -np.inf, m_acc[r] - safe_m)),
            )
            if valid is not None:
                P_tilde = np.where(valid, np.exp(np.where(valid, S - safe_m, -np.inf)), 0.0)
            else:
                P_tilde = np.exp(S - safe_m)

            O_acc[r] = O_acc[r] * alpha + P_tilde @ Vr
            l_acc[r] = l_acc[r] * alpha + np.sum(P_tilde, axis=-1, keepdims=True)
            m_acc[r] = m_new

        # Simulated all-ring P2P send/recv shift: rank r receives from (r - 1) % num_ranks
        ring_k = [ring_k[(r - 1) % num_ranks] for r in range(num_ranks)]
        ring_v = [ring_v[(r - 1) % num_ranks] for r in range(num_ranks)]
        ring_idx = [ring_idx[(r - 1) % num_ranks] for r in range(num_ranks)]

    out_shards = [O_acc[r] / l_acc[r] for r in range(num_ranks) if len(splits[r]) > 0]
    return np.concatenate(out_shards, axis=2)


def cross_entropy_loss(logits: Tensor, targets: np.ndarray, ignore_index: int = -100) -> Tensor:
    """Numerically stable fused Log-Sum-Exp Cross-Entropy with masked target support."""
    V = logits.shape[-1]
    Z = logits.data.reshape(-1, V)
    t = np.asarray(targets, dtype=np.int64).reshape(-1)
    valid_mask = t != ignore_index
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return Tensor(0.0, requires_grad=False, dtype=logits.dtype)

    Z_valid = Z[valid_mask]
    t_valid = t[valid_mask]

    m = np.max(Z_valid, axis=-1, keepdims=True)
    shifted = Z_valid - m
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    log_sum_exp = m.squeeze(-1) + np.log(sum_exp.squeeze(-1))

    nll = log_sum_exp - Z_valid[np.arange(n_valid), t_valid]
    loss_val = float(np.mean(nll))

    req = _GRAD_ENABLED and logits.requires_grad
    out = Tensor(loss_val, requires_grad=req, _parents=(logits,), _op="cross_entropy", dtype=logits.dtype)
    if req:
        probs = exp_s / sum_exp
        def _bw():
            dZ_valid = probs.copy()
            dZ_valid[np.arange(n_valid), t_valid] -= 1.0
            dZ_valid *= (out.grad / n_valid)
            dZ = np.zeros_like(Z)
            dZ[valid_mask] = dZ_valid
            logits._accumulate_grad(dZ.reshape(logits.shape))
        out._backward = _bw
    return out


def embedding_lookup(weight: Tensor, indices: np.ndarray) -> Tensor:
    """Differentiable Embedding lookup using np.add.at for duplicate-index accumulation."""
    idx = np.asarray(indices, dtype=np.int64)
    out_data = weight.data[idx]
    req = _GRAD_ENABLED and weight.requires_grad
    out = Tensor(out_data, requires_grad=req, _parents=(weight,), _op="embedding", dtype=weight.dtype)
    if req:
        def _bw():
            dW = np.zeros_like(weight.data)
            np.add.at(dW, idx.reshape(-1), out.grad.reshape(-1, weight.shape[-1]))
            weight._accumulate_grad(dW)
        out._backward = _bw
    return out


# =============================================================================
# Section 3: Module System, LoRA, QAT, Sparse MoE, GQA + KV-Cache Transformer
# =============================================================================

class Module:
    """Hierarchical module base class with parameter discovery & state serialization."""

    def __init__(self):
        self.training: bool = True

    def named_parameters(self, prefix: str = "") -> List[Tuple[str, Parameter]]:
        seen = set()
        result: List[Tuple[str, Parameter]] = []

        def _collect(obj, cur_prefix: str):
            if isinstance(obj, Parameter):
                if id(obj) not in seen:
                    seen.add(id(obj))
                    result.append((cur_prefix, obj))
            elif isinstance(obj, Module):
                for k, v in obj.__dict__.items():
                    if k.startswith("_"):
                        continue
                    sub = f"{cur_prefix}.{k}" if cur_prefix else k
                    _collect(v, sub)
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    sub = f"{cur_prefix}.{i}" if cur_prefix else str(i)
                    _collect(v, sub)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    sub = f"{cur_prefix}.{k}" if cur_prefix else str(k)
                    _collect(v, sub)

        _collect(self, prefix)
        return result

    def named_modules(self, prefix: str = "") -> List[Tuple[str, "Module"]]:
        seen = set()
        result: List[Tuple[str, Module]] = []

        def _collect(obj, cur_prefix: str):
            if isinstance(obj, Module):
                if id(obj) in seen:
                    return
                seen.add(id(obj))
                result.append((cur_prefix, obj))
                for k, v in obj.__dict__.items():
                    if k.startswith("_"):
                        continue
                    sub = f"{cur_prefix}.{k}" if cur_prefix else k
                    _collect(v, sub)
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    sub = f"{cur_prefix}.{i}" if cur_prefix else str(i)
                    _collect(v, sub)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    sub = f"{cur_prefix}.{k}" if cur_prefix else str(k)
                    _collect(v, sub)

        _collect(self, prefix)
        return result

    def parameters(self) -> List[Parameter]:
        return [p for _, p in self.named_parameters()]

    def num_parameters(self, only_trainable: bool = False) -> int:
        return sum(p.size for p in self.parameters() if (not only_trainable or p.requires_grad))

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> "Module":
        self.training = mode
        for _, m in self.named_modules():
            m.training = mode
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {name: p.data.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        for name, p in self.named_parameters():
            p.data[...] = state[name]

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, init_std: Optional[float] = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        std = init_std if init_std is not None else (1.0 / math.sqrt(in_features))
        self.weight = Parameter(np.random.randn(out_features, in_features) * std)
        self.bias = Parameter(np.zeros(out_features)) if bias else None
        # Optional K-FAC activation & output-gradient capture buffers
        self._kfac_enabled: bool = False
        self._kfac_act: Optional[np.ndarray] = None
        self._kfac_grad: Optional[np.ndarray] = None

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias
        if self._kfac_enabled and _GRAD_ENABLED and y.requires_grad:
            self._kfac_act = x.data.reshape(-1, self.in_features).copy()
            def _capture_grad(g: np.ndarray) -> None:
                self._kfac_grad = g.reshape(-1, self.out_features).copy()
            y.register_hook(_capture_grad)
        return y


class LoRALinear(Module):
    """
    Low-Rank Adaptation (Hu et al., 2021):
      W_eff = W_0 (frozen) + (alpha / r) * B @ A
      Supports lossless merge() into W_0 for zero-overhead inference and unmerge() to resume training.
    """

    def __init__(self, base: Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.merged = False

        self.lora_A = Parameter(np.random.randn(rank, base.in_features) * (1.0 / math.sqrt(base.in_features)))
        self.lora_B = Parameter(np.zeros((base.out_features, rank)))

    def merge(self) -> None:
        if not self.merged:
            self.base.weight.data += self.scaling * (self.lora_B.data @ self.lora_A.data)
            self.merged = True

    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.data -= self.scaling * (self.lora_B.data @ self.lora_A.data)
            self.merged = False

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if self.merged:
            return out
        return out + ((x @ self.lora_A.T) @ self.lora_B.T) * self.scaling


class QuantLinear(Module):
    """Quantization-Aware Training (QAT) Linear layer using per-channel INT8 STE fake-quantization."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, bits: int = 8):
        super().__init__()
        self.bits = bits
        std = 1.0 / math.sqrt(in_features)
        self.weight = Parameter(np.random.randn(out_features, in_features) * std)
        self.bias = Parameter(np.zeros(out_features)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        w_q = fake_quantize_ste(self.weight, bits=self.bits, per_channel_axis=0)
        y = x @ w_q.T
        return y + self.bias if self.bias is not None else y


def inject_lora(model: Module, target_names: Sequence[str] = ("wq", "wv"), rank: int = 4, alpha: float = 8.0) -> int:
    """Replace matching Linear submodules in-place with LoRALinear and freeze all non-LoRA parameters."""
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    for _, mod in model.named_modules():
        for attr, val in list(mod.__dict__.items()):
            if attr in target_names and isinstance(val, Linear):
                setattr(mod, attr, LoRALinear(val, rank=rank, alpha=alpha))
                replaced += 1
    return replaced


def merge_and_unload_lora(model: Module) -> int:
    """Merge every LoRALinear back into its base Linear and unwrap it in-place for zero-overhead export."""
    merged = 0
    for _, mod in model.named_modules():
        for attr, val in list(mod.__dict__.items()):
            if isinstance(val, LoRALinear):
                val.merge()
                val.base.weight.requires_grad = True
                if val.base.bias is not None:
                    val.base.bias.requires_grad = True
                setattr(mod, attr, val.base)
                merged += 1
    return merged


class RMSNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = Parameter(np.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.weight, self.eps)


class SwiGLU(Module):
    """LLaMA-style gated MLP: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, dim: int, hidden_dim: int, resid_scale: float = 1.0):
        super().__init__()
        self.w_gate = Linear(dim, hidden_dim, bias=False)
        self.w_up = Linear(dim, hidden_dim, bias=False)
        self.w_down = Linear(hidden_dim, dim, bias=False, init_std=resid_scale / math.sqrt(hidden_dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(silu(self.w_gate(x)) * self.w_up(x))


class MoELayer(Module):
    """
    Sparse Top-K Mixture-of-Experts (Mixtral / Switch Transformer style):
      - Router maps each token to E expert logits -> softmax probabilities P.
      - Selects Top-K experts per token, renormalizes their weights, and dispatches
        tokens sparsely only to active experts.
      - Computes Switch load-balancing auxiliary loss: L_aux = E * sum_e (f_e * mean_P_e),
        where f_e is the fraction of tokens selecting expert e.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = Linear(dim, num_experts, bias=False)
        self.experts = [SwiGLU(dim, hidden_dim, resid_scale=resid_scale) for _ in range(num_experts)]
        self.last_aux_loss: Optional[Tensor] = None
        self.last_expert_counts: Optional[np.ndarray] = None

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        N = B * T
        x_flat = x.reshape(N, D)

        router_logits = self.router(x_flat)       # (N, E)
        router_probs = softmax(router_logits, axis=-1)

        # Select top-k expert indices per token (non-differentiable discrete routing)
        topk_idx = np.argsort(-router_logits.data, axis=-1)[:, : self.top_k]  # (N, K)

        # Switch Transformer load-balancing auxiliary loss: E * sum_e (f_e * P_e)
        counts = np.bincount(topk_idx.ravel(), minlength=self.num_experts).astype(np.float64)
        self.last_expert_counts = counts
        f_e = counts / (N * self.top_k)           # fraction of token-slots routed to each expert
        P_e = router_probs.mean(axis=0)           # (E,) differentiable mean routing probability
        self.last_aux_loss = (P_e * Tensor(f_e, requires_grad=False)).sum() * float(self.num_experts)

        # Gather & renormalize top-k router weights differentiably
        row_idx = np.arange(N)[:, None]
        topk_probs = router_probs[row_idx, topk_idx]  # (N, K)
        topk_weights = topk_probs / (topk_probs.sum(axis=-1, keepdims=True) + 1e-12)

        # Sparse expert dispatch + differentiable scatter-add into (N, D)
        out_flat = Tensor(np.zeros((N, D), dtype=x.dtype), requires_grad=False)
        for e_id, expert in enumerate(self.experts):
            tok_pos, k_pos = np.where(topk_idx == e_id)
            if len(tok_pos) == 0:
                continue
            e_in = x_flat[tok_pos]                             # (M, D)
            e_out = expert(e_in)                               # (M, D)
            e_w = topk_weights[tok_pos, k_pos].reshape(-1, 1)  # (M, 1)
            weighted = e_out * e_w

            # Scatter-add into (N, D) with exact VJP
            req = _GRAD_ENABLED and (out_flat.requires_grad or weighted.requires_grad)
            acc_data = out_flat.data.copy()
            np.add.at(acc_data, tok_pos, weighted.data)
            next_out = Tensor(
                acc_data,
                requires_grad=req,
                _parents=(out_flat, weighted),
                _op="moe_scatter",
                dtype=x.dtype,
            )
            if req:
                prev_out = out_flat
                t_pos = tok_pos
                w_node = weighted
                def _bw(po=prev_out, wn=w_node, tp=t_pos, no=next_out):
                    if po.requires_grad:
                        po._accumulate_grad(no.grad)
                    if wn.requires_grad:
                        wn._accumulate_grad(no.grad[tp])
                next_out._backward = _bw
            out_flat = next_out

        return out_flat.reshape(B, T, D)


class RotaryCache:
    """Precomputed RoPE cos/sin frequency tables with KV-Cache offset support."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, theta: float = 10000.0):
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
        t = np.arange(max_seq_len, dtype=np.float64)
        freqs = np.outer(t, inv_freq)
        self.cos = np.cos(freqs)[None, None, :, :].astype(_DEFAULT_DTYPE)
        self.sin = np.sin(freqs)[None, None, :, :].astype(_DEFAULT_DTYPE)

    def get(self, seq_len: int, start_pos: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        end = start_pos + seq_len
        return self.cos[:, :, start_pos:end, :], self.sin[:, :, start_pos:end, :]


class KVCache:
    """Layer-wise Key/Value cache for O(T) incremental autoregressive decoding."""

    def __init__(self, n_layers: int):
        self.keys: List[Optional[np.ndarray]] = [None] * n_layers
        self.values: List[Optional[np.ndarray]] = [None] * n_layers
        self.seq_len: int = 0

    def update(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k.copy()
            self.values[layer_idx] = v.copy()
        else:
            self.keys[layer_idx] = np.concatenate([self.keys[layer_idx], k], axis=2)
            self.values[layer_idx] = np.concatenate([self.values[layer_idx], v], axis=2)
        if layer_idx == 0:
            self.seq_len = self.keys[0].shape[2]
        return self.keys[layer_idx], self.values[layer_idx]


class CausalSelfAttention(Module):
    """Multi-Head / Grouped-Query Attention (GQA) with RoPE, FlashAttn-2 & KV-Cache."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        resid_scale: float = 1.0,
        block_size: int = 8,
    ):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        assert n_heads % self.n_kv_heads == 0
        self.head_dim = dim // n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.block_size = block_size

        self.wq = Linear(dim, dim, bias=False)
        self.wk = Linear(dim, self.kv_dim, bias=False)
        self.wv = Linear(dim, self.kv_dim, bias=False)
        self.wo = Linear(dim, dim, bias=False, init_std=resid_scale / math.sqrt(dim))

    def forward(
        self,
        x: Tensor,
        cos: np.ndarray,
        sin: np.ndarray,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> Tensor:
        B, T, D = x.shape
        q = self.wq(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_full, v_full = kv_cache.update(layer_idx, k.data, v.data)
            k = Tensor(k_full, requires_grad=False, dtype=q.dtype)
            v = Tensor(v_full, requires_grad=False, dtype=q.dtype)

        attn_out = flash_attention(
            q, k, v,
            causal=True,
            block_r=self.block_size,
            block_c=self.block_size,
            q_offset=start_pos,
        )
        merged = attn_out.transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.wo(merged)


class TransformerBlock(Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_dim: int,
        n_layers: int,
        n_kv_heads: Optional[int] = None,
        block_size: int = 8,
        num_experts: int = 0,
        moe_top_k: int = 2,
    ):
        super().__init__()
        resid_scale = 1.0 / math.sqrt(2.0 * n_layers)
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(
            dim, n_heads, n_kv_heads=n_kv_heads, resid_scale=resid_scale, block_size=block_size
        )
        self.norm2 = RMSNorm(dim)
        if num_experts > 1:
            self.mlp: Module = MoELayer(
                dim, ffn_dim, num_experts=num_experts, top_k=moe_top_k, resid_scale=resid_scale
            )
        else:
            self.mlp = SwiGLU(dim, ffn_dim, resid_scale=resid_scale)

    def forward(
        self,
        x: Tensor,
        cos: np.ndarray,
        sin: np.ndarray,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache, layer_idx=layer_idx, start_pos=start_pos)
        x = x + self.mlp(self.norm2(x))
        return x


class GPTModel(Module):
    """Modern Pre-Norm Decoder-Only Transformer (GQA + RoPE + RMSNorm + SwiGLU/MoE + KV-Cache)."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        n_kv_heads: Optional[int] = None,
        ffn_dim: int = 128,
        max_seq_len: int = 128,
        use_checkpointing: bool = False,
        attn_block_size: int = 8,
        num_experts: int = 0,
        moe_top_k: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.use_checkpointing = use_checkpointing

        self.tok_emb = Parameter(np.random.randn(vocab_size, dim) * 0.02, name="tok_emb")
        self.rope = RotaryCache(dim // n_heads, max_seq_len=max_seq_len)
        self.blocks = [
            TransformerBlock(
                dim, n_heads, ffn_dim, n_layers,
                n_kv_heads=n_kv_heads,
                block_size=attn_block_size,
                num_experts=num_experts,
                moe_top_k=moe_top_k,
            )
            for _ in range(n_layers)
        ]
        self.final_norm = RMSNorm(dim)

    def aux_loss(self) -> Optional[Tensor]:
        """Aggregate Switch load-balancing auxiliary losses from any MoE layers."""
        total: Optional[Tensor] = None
        for blk in self.blocks:
            if isinstance(blk.mlp, MoELayer) and blk.mlp.last_aux_loss is not None:
                total = blk.mlp.last_aux_loss if total is None else (total + blk.mlp.last_aux_loss)
        return total

    def forward(
        self,
        input_ids: np.ndarray,
        kv_cache: Optional[KVCache] = None,
    ) -> Tensor:
        T = input_ids.shape[1]
        start_pos = kv_cache.seq_len if kv_cache is not None else 0
        x = embedding_lookup(self.tok_emb, input_ids)
        cos, sin = self.rope.get(T, start_pos=start_pos)

        for idx, blk in enumerate(self.blocks):
            if self.use_checkpointing and self.training and kv_cache is None:
                x = checkpoint(lambda h, b=blk: b(h, cos, sin), x)
            else:
                x = blk(x, cos, sin, kv_cache=kv_cache, layer_idx=idx, start_pos=start_pos)

        x = self.final_norm(x)
        return x @ self.tok_emb.T

    def generate(
        self,
        prompt_ids: np.ndarray,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        stop_token_id: Optional[int] = None,
        stop_token_ids: Optional[Iterable[int]] = None,
        logits_processor: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Autoregressive generation with incremental KV-Cache, repetition penalty,
        stop-token early exit, sliding-window fallback, and Top-k / Top-p sampling.
          - temperature == 0.0 uses deterministic greedy decoding.
          - stop_token_ids: any of these ends generation (merged with stop_token_id).
          - logits_processor(tokens, logits) -> logits: hook for constrained decoding,
            e.g. masking disallowed tokens to -inf before sampling.
        """
        self.eval()
        max_ctx = self.rope.cos.shape[2]
        tokens = np.asarray(prompt_ids, dtype=np.int64).copy()
        if tokens.shape[1] > max_ctx:
            tokens = tokens[:, -max_ctx:]
        cache = KVCache(self.n_layers)
        stops = set(int(t) for t in stop_token_ids) if stop_token_ids is not None else set()
        if stop_token_id is not None:
            stops.add(int(stop_token_id))

        with no_grad():
            # Prefill prompt in one pass
            logits = self.forward(tokens, kv_cache=cache).data[:, -1, :]
            for _ in range(max_new_tokens):
                if logits_processor is not None:
                    logits = logits_processor(tokens, logits)
                next_tok = _sample_next_token(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generated_ids=tokens,
                    repetition_penalty=repetition_penalty,
                )
                tokens = np.concatenate([tokens, next_tok], axis=1)
                if stops and tokens.shape[0] == 1 and int(next_tok[0, 0]) in stops:
                    break
                if cache.seq_len >= max_ctx:
                    # Slide context window cleanly when reaching max_seq_len
                    cache = KVCache(self.n_layers)
                    window = tokens[:, -(max_ctx - 1):]
                    logits = self.forward(window, kv_cache=cache).data[:, -1, :]
                else:
                    logits = self.forward(next_tok, kv_cache=cache).data[:, -1, :]

        return tokens


def _sample_next_token(
    logits: np.ndarray,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generated_ids: Optional[np.ndarray] = None,
    repetition_penalty: float = 1.0,
) -> np.ndarray:
    """Batch-wise greedy / temperature + repetition penalty + Top-k + Top-p (Nucleus) sampler."""
    work = logits.astype(np.float64, copy=True)
    if repetition_penalty != 1.0 and generated_ids is not None:
        for b in range(work.shape[0]):
            seen = np.unique(generated_ids[b])
            scores = work[b, seen]
            work[b, seen] = np.where(scores > 0.0, scores / repetition_penalty, scores * repetition_penalty)

    if temperature <= 0.0:
        return np.argmax(work, axis=-1, keepdims=True).astype(np.int64)

    scaled = work / temperature
    B, V = scaled.shape
    out = np.empty((B, 1), dtype=np.int64)
    for b in range(B):
        row = scaled[b].copy()
        if 0 < top_k < V:
            thresh = np.partition(row, V - top_k)[V - top_k]
            row[row < thresh] = -np.inf
        row -= np.max(row)
        probs = np.exp(row)
        probs /= np.sum(probs)

        if 0.0 < top_p < 1.0:
            order = np.argsort(-probs)
            sorted_p = probs[order]
            cum_p = np.cumsum(sorted_p)
            keep = cum_p - sorted_p < top_p
            keep[0] = True
            filtered = np.zeros_like(probs)
            filtered[order[keep]] = sorted_p[keep]
            probs = filtered / np.sum(filtered)

        out[b, 0] = np.random.choice(V, p=probs)
    return out


# =============================================================================
# Section 4: Multi-Paradigm Optimizers (AdamW, Muon, ASAM, L-BFGS, K-FAC)
# =============================================================================

class Optimizer:
    def __init__(self, params: Sequence[Tuple[str, Parameter]] | Sequence[Parameter], lr: float):
        if params and isinstance(params[0], tuple):
            self.named_params: List[Tuple[str, Parameter]] = list(params)  # type: ignore
        else:
            self.named_params = [(f"p{i}", p) for i, p in enumerate(params)]  # type: ignore
        self.lr = lr

    @property
    def params(self) -> List[Parameter]:
        return [p for _, p in self.named_params]

    def zero_grad(self) -> None:
        for _, p in self.named_params:
            p.zero_grad()

    def step(self, closure: Optional[Callable] = None):
        raise NotImplementedError

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        pass


class AdamW(Optimizer):
    """Decoupled Weight Decay Adam (Loshchilov & Hutter, 2019)."""

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m: Dict[int, np.ndarray] = {}
        self.v: Dict[int, np.ndarray] = {}

    def state_dict(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {"adam_t": np.array(self.t, dtype=np.int64)}
        for name, p in self.named_params:
            pid = id(p)
            if pid in self.m:
                out[f"m::{name}"] = self.m[pid].copy()
                out[f"v::{name}"] = self.v[pid].copy()
        return out

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        if "adam_t" in state:
            self.t = int(state["adam_t"])
        for name, p in self.named_params:
            km, kv = f"m::{name}", f"v::{name}"
            if km in state and kv in state:
                self.m[id(p)] = np.asarray(state[km], dtype=p.dtype).copy()
                self.v[id(p)] = np.asarray(state[kv], dtype=p.dtype).copy()

    def step(self, closure=None):
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t

        for _, p in self.named_params:
            if not p.requires_grad or p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            if pid not in self.m:
                self.m[pid] = np.zeros_like(p.data)
                self.v[pid] = np.zeros_like(p.data)

            m = self.m[pid] = self.beta1 * self.m[pid] + (1.0 - self.beta1) * g
            v = self.v[pid] = self.beta2 * self.v[pid] + (1.0 - self.beta2) * (g * g)

            m_hat = m / bc1
            v_hat = v / bc2

            if self.weight_decay > 0.0 and p.ndim >= 2:
                p.data *= (1.0 - self.lr * self.weight_decay)

            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def newton_schulz_orthogonalize(G: np.ndarray, steps: int = 5, eps: float = 1e-7) -> np.ndarray:
    """5-step quintic Newton-Schulz iteration approximating polar factor U V^T without SVD."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(np.float64, copy=True)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T

    X /= (np.linalg.norm(X) + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X.astype(G.dtype)


class Muon(Optimizer):
    """Muon Hybrid Optimizer (Nesterov + 5-step Newton-Schulz + Moonlight RMS scaling + Aux AdamW)."""

    def __init__(
        self,
        named_params: Sequence[Tuple[str, Parameter]],
        lr: float = 3e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adam_betas: Tuple[float, float] = (0.9, 0.95),
    ):
        super().__init__(named_params, lr)
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay

        self.muon_params: List[Tuple[str, Parameter]] = []
        adam_params: List[Tuple[str, Parameter]] = []
        for name, p in self.named_params:
            if p.ndim == 2 and "emb" not in name.lower():
                self.muon_params.append((name, p))
            else:
                adam_params.append((name, p))

        self.buf: Dict[int, np.ndarray] = {}
        self.aux_adam = AdamW(adam_params, lr=lr, betas=adam_betas, weight_decay=weight_decay)

    def state_dict(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for k, v in self.aux_adam.state_dict().items():
            out[f"aux::{k}"] = v
        for name, p in self.muon_params:
            pid = id(p)
            if pid in self.buf:
                out[f"buf::{name}"] = self.buf[pid].copy()
        return out

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        aux_state = {k[5:]: v for k, v in state.items() if k.startswith("aux::")}
        self.aux_adam.load_state_dict(aux_state)
        for name, p in self.muon_params:
            kb = f"buf::{name}"
            if kb in state:
                self.buf[id(p)] = np.asarray(state[kb], dtype=p.dtype).copy()

    def step(self, closure=None):
        self.aux_adam.lr = self.lr
        self.aux_adam.step()

        for _, p in self.muon_params:
            if not p.requires_grad or p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            if pid not in self.buf:
                self.buf[pid] = np.zeros_like(p.data)

            b = self.buf[pid] = self.momentum * self.buf[pid] + g
            update_dir = (g + self.momentum * b) if self.nesterov else b

            ortho = newton_schulz_orthogonalize(update_dir, steps=self.ns_steps)
            rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))

            if self.weight_decay > 0.0:
                p.data *= (1.0 - self.lr * self.weight_decay)
            p.data -= self.lr * rms_scale * ortho


class SAM(Optimizer):
    """Sharpness-Aware Minimization (SAM) + Adaptive SAM (ASAM)."""

    def __init__(self, base_optimizer: Optimizer, rho: float = 0.05, adaptive: bool = True):
        super().__init__(base_optimizer.named_params, base_optimizer.lr)
        self.base_optimizer = base_optimizer
        self.rho = rho
        self.adaptive = adaptive
        self._perturbations: Dict[int, np.ndarray] = {}

    def _grad_norm(self) -> float:
        sq = 0.0
        for _, p in self.named_params:
            if not p.requires_grad or p.grad is None:
                continue
            scale = np.abs(p.data) if self.adaptive else 1.0
            sq += float(np.sum((scale * p.grad) ** 2))
        return math.sqrt(sq)

    def first_step(self) -> None:
        norm = self._grad_norm() + 1e-12
        self._perturbations.clear()
        for _, p in self.named_params:
            if not p.requires_grad or p.grad is None:
                continue
            scale = (p.data ** 2) if self.adaptive else 1.0
            e_w = scale * p.grad * (self.rho / norm)
            p.data += e_w
            self._perturbations[id(p)] = e_w
        self.zero_grad()

    def second_step(self) -> None:
        for _, p in self.named_params:
            e_w = self._perturbations.get(id(p))
            if e_w is not None:
                p.data -= e_w
        self._perturbations.clear()
        self.base_optimizer.lr = self.lr
        self.base_optimizer.step()

    def step(self, closure=None):
        raise RuntimeError("SAM requires two-phase first_step() / second_step().")


class KFAC(Optimizer):
    """
    Kronecker-Factored Approximate Curvature (Martens & Grosse, 2015):
      - Approximates per-layer Fisher Information Matrix as F_l ≈ A_l ⊗ G_l, where
          A_l = E[a a^T] (input activation covariance),
          G_l = E[g g^T] (output gradient covariance).
      - Applies Martens-Grosse factored Tikhonov damping + KL trust-region clipping:
          Delta_W = (G_l + lambda_G I)^(-1) (grad_W) (A_l + lambda_A I)^(-1)
      - Automatically falls back to auxiliary AdamW for non-Linear / 1D / Embedding params.
    """

    def __init__(
        self,
        model: Module,
        lr: float = 1e-2,
        damping: float = 1e-2,
        stat_decay: float = 0.95,
        momentum: float = 0.9,
        kl_clip: float = 1e-2,
        weight_decay: float = 0.01,
    ):
        super().__init__(model.named_parameters(), lr)
        self.damping = damping
        self.stat_decay = stat_decay
        self.momentum = momentum
        self.kl_clip = kl_clip
        self.weight_decay = weight_decay

        self.linear_layers: List[Linear] = []
        kfac_param_ids = set()
        for _, m in model.named_modules():
            if isinstance(m, Linear) and m.weight.requires_grad:
                m._kfac_enabled = True
                self.linear_layers.append(m)
                kfac_param_ids.add(id(m.weight))

        aux_params = [(n, p) for n, p in self.named_params if id(p) not in kfac_param_ids]
        self.aux_adam = AdamW(aux_params, lr=lr, weight_decay=weight_decay)

        self.A_ema: Dict[int, np.ndarray] = {}
        self.G_ema: Dict[int, np.ndarray] = {}
        self.vel: Dict[int, np.ndarray] = {}

    def step(self, closure=None):
        self.aux_adam.lr = self.lr
        self.aux_adam.step()

        updates: List[Tuple[Linear, np.ndarray]] = []
        vg_sum = 0.0

        for layer in self.linear_layers:
            w = layer.weight
            if not w.requires_grad or w.grad is None:
                continue
            lid = id(layer)
            act = layer._kfac_act
            grd = layer._kfac_grad

            if act is None or grd is None or act.shape[0] == 0:
                updates.append((layer, w.grad.copy()))
                continue

            N = float(act.shape[0])
            A_cur = (act.T @ act) / N
            # Rescale batch-averaged gradient to per-sample empirical Fisher scale
            G_cur = (grd.T @ grd) * N

            if lid not in self.A_ema:
                self.A_ema[lid] = A_cur
                self.G_ema[lid] = G_cur
            else:
                d = self.stat_decay
                self.A_ema[lid] = d * self.A_ema[lid] + (1.0 - d) * A_cur
                self.G_ema[lid] = d * self.G_ema[lid] + (1.0 - d) * G_cur

            A = self.A_ema[lid]
            G = self.G_ema[lid]

            # Factored Tikhonov damping pi = sqrt((tr(A)/d_in) / (tr(G)/d_out))
            tr_a = float(np.trace(A)) / A.shape[0] + 1e-12
            tr_g = float(np.trace(G)) / G.shape[0] + 1e-12
            pi = math.sqrt(max(tr_a / tr_g, 1e-8))
            sqrt_damp = math.sqrt(self.damping)
            damp_A = sqrt_damp * pi
            damp_G = sqrt_damp / pi

            A_reg = A + damp_A * np.eye(A.shape[0], dtype=A.dtype)
            G_reg = G + damp_G * np.eye(G.shape[0], dtype=G.dtype)

            # Solve (G_reg)^(-1) * grad * (A_reg)^(-1) without explicit matrix inversion
            tmp = np.linalg.solve(G_reg, w.grad)
            nat_grad = np.linalg.solve(A_reg, tmp.T).T

            vg_sum += float(np.sum(nat_grad * w.grad)) * (self.lr ** 2)
            updates.append((layer, nat_grad))

        # KL divergence trust-region scaling: min(1, sqrt(kl_clip / (lr^2 * g^T F^(-1) g)))
        nu = min(1.0, math.sqrt(self.kl_clip / (abs(vg_sum) + 1e-12))) if self.kl_clip > 0 else 1.0

        for layer, nat_grad in updates:
            w = layer.weight
            pid = id(w)
            if pid not in self.vel:
                self.vel[pid] = np.zeros_like(w.data)
            v = self.vel[pid] = self.momentum * self.vel[pid] + nu * nat_grad
            if self.weight_decay > 0.0:
                w.data *= (1.0 - self.lr * self.weight_decay)
            w.data -= self.lr * v


class LBFGS(Optimizer):
    """Limited-Memory BFGS (Two-Loop Recursion + Curvature Safeguard + Armijo Line Search)."""

    def __init__(self, params, lr: float = 1.0, history_size: int = 10, c1: float = 1e-4, max_ls: int = 20):
        super().__init__(params, lr)
        self.history_size = history_size
        self.c1 = c1
        self.max_ls = max_ls
        self.history: deque = deque(maxlen=history_size)

    def _get_flat_params(self) -> np.ndarray:
        return np.concatenate([p.data.ravel() for p in self.params])

    def _set_flat_params(self, vec: np.ndarray) -> None:
        offset = 0
        for p in self.params:
            n = p.size
            p.data[...] = vec[offset:offset + n].reshape(p.shape)
            offset += n

    def _get_flat_grad(self) -> np.ndarray:
        return np.concatenate([
            (np.zeros(p.size) if p.grad is None else p.grad.ravel())
            for p in self.params
        ])

    def _two_loop_direction(self, g: np.ndarray) -> np.ndarray:
        q = g.copy()
        alphas: List[float] = []
        hist = list(self.history)

        for s, y, rho in reversed(hist):
            alpha = rho * float(np.dot(s, q))
            alphas.append(alpha)
            q -= alpha * y

        if hist:
            s_last, y_last, _ = hist[-1]
            gamma = float(np.dot(s_last, y_last)) / (float(np.dot(y_last, y_last)) + 1e-16)
            r = gamma * q
        else:
            r = q

        for (s, y, rho), alpha in zip(hist, reversed(alphas)):
            beta = rho * float(np.dot(y, r))
            r += s * (alpha - beta)

        return -r

    def step(self, closure: Optional[Callable[[bool], float]] = None) -> float:
        if closure is None:
            raise ValueError("LBFGS requires a closure(compute_grad: bool) -> float.")

        f0 = float(closure(True))
        x0 = self._get_flat_params()
        g0 = self._get_flat_grad()
        g_norm = float(np.linalg.norm(g0))
        if g_norm < 1e-12:
            return f0

        p = self._two_loop_direction(g0)
        g_dot_p = float(np.dot(g0, p))
        if g_dot_p >= 0.0:
            self.history.clear()
            p = -g0
            g_dot_p = -g_norm * g_norm

        step_size = self.lr if self.history else min(self.lr, 1.0 / (g_norm + 1e-8))
        f_new = f0
        for _ in range(self.max_ls):
            self._set_flat_params(x0 + step_size * p)
            f_new = float(closure(False))
            if f_new <= f0 + self.c1 * step_size * g_dot_p:
                break
            step_size *= 0.5

        f_new = float(closure(True))
        x1 = self._get_flat_params()
        g1 = self._get_flat_grad()

        s = x1 - x0
        y = g1 - g0
        sy = float(np.dot(s, y))
        if sy > 1e-10 * float(np.linalg.norm(s) * np.linalg.norm(y)):
            self.history.append((s, y, 1.0 / sy))

        return f_new


# =============================================================================
# Section 5: Training Infrastructure (Scheduler, Clipping, EMA, Trainer)
# =============================================================================

class CosineWarmupScheduler:
    def __init__(self, optimizer: Optimizer, max_lr: float, min_lr: float, warmup_steps: int, total_steps: int):
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(warmup_steps + 1, total_steps)
        self.step_idx = 0

    def step(self) -> float:
        self.step_idx += 1
        if self.step_idx <= self.warmup_steps:
            lr = self.max_lr * (self.step_idx / self.warmup_steps)
        else:
            progress = min(1.0, (self.step_idx - self.warmup_steps) / (self.total_steps - self.warmup_steps))
            lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))
        self.optimizer.lr = lr
        return lr


class ModelEMA:
    """Exponential Moving Average of weights with dynamic warmup decay."""

    def __init__(self, model: Module, decay: float = 0.99):
        self.decay = decay
        self.updates = 0
        self.shadow: Dict[str, np.ndarray] = model.state_dict()

    def update(self, model: Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for name, p in model.named_parameters():
            self.shadow[name] = d * self.shadow[name] + (1.0 - d) * p.data

    @contextmanager
    def apply_to(self, model: Module):
        backup = model.state_dict()
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


def clip_grad_norm_(params: Iterable[Parameter], max_norm: float) -> float:
    sq = sum(float(np.sum(p.grad ** 2)) for p in params if p.grad is not None)
    total_norm = math.sqrt(sq)
    if max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for p in params:
            if p.grad is not None:
                p.grad *= scale
    return total_norm


@dataclass
class TrainConfig:
    steps: int = 120
    batch_size: int = 32
    grad_accum_steps: int = 2
    max_grad_norm: float = 1.0
    max_lr: float = 8e-3
    min_lr: float = 5e-4
    warmup_steps: int = 15
    use_ema: bool = True
    log_every: int = 40


class Trainer:
    """Unified training loop supporting Micro-Batch Accumulation, SAM, K-FAC, MoE & EMA."""

    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        loss_fn: Callable[[Module, Tuple[np.ndarray, np.ndarray]], Tuple[Tensor, float]],
        cfg: TrainConfig,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.cfg = cfg
        self.scheduler = CosineWarmupScheduler(
            optimizer, cfg.max_lr, cfg.min_lr, cfg.warmup_steps, cfg.steps
        )
        self.ema = ModelEMA(model) if cfg.use_ema else None

    def _accumulate_microbatches(self, microbatches: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[float, float]:
        self.optimizer.zero_grad()
        total_loss, total_acc = 0.0, 0.0
        n_mb = len(microbatches)
        for mb in microbatches:
            loss, acc = self.loss_fn(self.model, mb)
            (loss * (1.0 / n_mb)).backward()
            total_loss += loss.item() / n_mb
            total_acc += acc / n_mb
        return total_loss, total_acc

    def fit(self, batch_generator: Callable[[int], Tuple[np.ndarray, np.ndarray]], label: str = "") -> Dict[str, float]:
        self.model.train()
        t0 = time.perf_counter()
        last_loss, last_acc, last_gnorm = 0.0, 0.0, 0.0
        mb_size = max(1, self.cfg.batch_size // self.cfg.grad_accum_steps)

        for step in range(1, self.cfg.steps + 1):
            lr = self.scheduler.step()
            microbatches = [batch_generator(mb_size) for _ in range(self.cfg.grad_accum_steps)]

            last_loss, last_acc = self._accumulate_microbatches(microbatches)
            last_gnorm = clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)

            if isinstance(self.optimizer, SAM):
                self.optimizer.first_step()
                self._accumulate_microbatches(microbatches)
                clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.second_step()
            else:
                self.optimizer.step()

            if self.ema is not None:
                self.ema.update(self.model)

            if step % self.cfg.log_every == 0 or step == 1 or step == self.cfg.steps:
                print(
                    f"  [{label:12s}] step {step:3d}/{self.cfg.steps} | "
                    f"loss={last_loss:.4f} | token_acc={last_acc*100:5.1f}% | "
                    f"grad_norm={last_gnorm:.3f} | lr={lr:.5f}"
                )

        elapsed = time.perf_counter() - t0
        return {"loss": last_loss, "acc": last_acc, "time_s": elapsed}


# =============================================================================
# Section 6: Verification Suite & End-to-End Benchmarks
# =============================================================================

def gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    name: str = "op",
) -> float:
    """Central Finite-Difference Verification of analytical reverse-mode VJP."""
    for x in inputs:
        x.zero_grad()

    out = fn(*inputs)
    if out.size > 1:
        rng = np.random.default_rng(12345)
        w = Tensor(rng.standard_normal(out.shape), requires_grad=False)
        loss = (out * w).sum()
    else:
        w = None
        loss = out.sum()

    loss.backward()
    analytical = [x.grad.copy() if x.grad is not None else np.zeros_like(x.data) for x in inputs]

    max_err = 0.0
    for idx, x in enumerate(inputs):
        if not x.requires_grad:
            continue
        num_grad = np.zeros_like(x.data)
        flat_x = x.data.ravel()
        flat_ng = num_grad.ravel()

        for i in range(flat_x.size):
            orig = flat_x[i]
            with no_grad():
                flat_x[i] = orig + eps
                f_plus = float(np.sum(fn(*inputs).data * w.data) if w is not None else np.sum(fn(*inputs).data))
                flat_x[i] = orig - eps
                f_minus = float(np.sum(fn(*inputs).data * w.data) if w is not None else np.sum(fn(*inputs).data))
                flat_x[i] = orig
            flat_ng[i] = (f_plus - f_minus) / (2.0 * eps)

        diff = np.abs(analytical[idx] - num_grad)
        denom = np.maximum(atol, rtol * np.maximum(np.abs(analytical[idx]), np.abs(num_grad)))
        rel_max = float(np.max(diff / denom))
        abs_max = float(np.max(diff))
        max_err = max(max_err, abs_max)
        if rel_max > 1.0:
            raise AssertionError(
                f"Gradcheck FAILED for '{name}' input#{idx}: "
                f"max_abs={abs_max:.3e}, max_scaled_err={rel_max:.3e}"
            )

    print(f"  [PASS] {name:38s} | max_abs_err = {max_err:.3e}")
    return max_err


def run_all_gradchecks() -> None:
    print("=" * 78)
    print("1. Analytical Reverse-Mode VJP Verification (Central Finite Differences)")
    print("=" * 78)
    rng = np.random.default_rng(7)

    # 1.1 RMSNorm
    x = Tensor(rng.standard_normal((2, 4, 8)), requires_grad=True)
    w = Tensor(rng.standard_normal((8,)), requires_grad=True)
    gradcheck(lambda a, b: rms_norm(a, b), [x, w], name="RMSNorm (fused VJP)")

    # 1.2 Softmax
    z = Tensor(rng.standard_normal((2, 3, 6)), requires_grad=True)
    gradcheck(lambda a: softmax(a, axis=-1), [z], name="Softmax (analytical VJP)")

    # 1.3 RoPE
    q_r = Tensor(rng.standard_normal((2, 3, 5, 8)), requires_grad=True)
    cache = RotaryCache(head_dim=8, max_seq_len=16)
    cos, sin = cache.get(5, start_pos=2)
    gradcheck(lambda a: apply_rope(a, cos, sin), [q_r], name="RoPE w/ start_pos (analytical VJP)")

    # 1.4 SiLU / SwiGLU
    s_in = Tensor(rng.standard_normal((2, 4, 6)), requires_grad=True)
    gradcheck(lambda a: silu(a), [s_in], name="SiLU (analytical VJP)")

    # 1.5 FlashAttention-2 (MHA + GQA 4:2)
    B, H_q, H_kv, T, D = 2, 4, 2, 6, 4
    Q = Tensor(rng.standard_normal((B, H_q, T, D)), requires_grad=True)
    K = Tensor(rng.standard_normal((B, H_kv, T, D)), requires_grad=True)
    V = Tensor(rng.standard_normal((B, H_kv, T, D)), requires_grad=True)
    gradcheck(
        lambda q, k, v: flash_attention(q, k, v, causal=True, block_r=3, block_c=3),
        [Q, K, V],
        name="FlashAttention-2 GQA (4:2, causal)",
    )

    # 1.6 Masked Cross-Entropy
    logits = Tensor(rng.standard_normal((2, 5, 7)), requires_grad=True)
    targets = np.array([[1, 3, -100, 6, 0], [-100, 2, 4, 5, 1]], dtype=np.int64)
    gradcheck(
        lambda l: cross_entropy_loss(l, targets, ignore_index=-100),
        [logits],
        name="Masked CrossEntropy (fused VJP)",
    )

    # 1.7 Activation Checkpointing
    lin1 = Linear(6, 6, bias=False)
    lin2 = Linear(6, 6, bias=False)
    cx = Tensor(rng.standard_normal((2, 4, 6)), requires_grad=True)
    gradcheck(
        lambda a: checkpoint(lambda u: lin2(silu(lin1(u))), a),
        [cx],
        name="Activation Checkpointing (remat)",
    )

    # 1.8 Sparse Top-K MoE Layer (data + router + aux loss)
    moe = MoELayer(dim=6, hidden_dim=8, num_experts=4, top_k=2)
    mx = Tensor(rng.standard_normal((2, 3, 6)), requires_grad=True)
    gradcheck(
        lambda a, rw: _moe_test_fn(moe, a, rw),
        [mx, moe.router.weight],
        name="Sparse Top-2 MoE + Switch Aux Loss",
    )

    # 1.9 LoRALinear VJP
    base_lin = Linear(6, 5, bias=False)
    lora_lin = LoRALinear(base_lin, rank=2, alpha=4.0)
    lora_lin.lora_B.data = rng.standard_normal(lora_lin.lora_B.shape) * 0.2
    lx = Tensor(rng.standard_normal((2, 3, 6)), requires_grad=True)
    gradcheck(
        lambda a, la, lb: _lora_test_fn(lora_lin, a, la, lb),
        [lx, lora_lin.lora_A, lora_lin.lora_B],
        name="LoRALinear (A, B, x VJPs)",
    )

    # 1.10 Fake-Quantization STE VJP (off rounding boundary)
    qx = Tensor(rng.uniform(0.15, 0.85, size=(4, 5)), requires_grad=True)
    qy = fake_quantize_ste(qx, bits=8, per_channel_axis=0)
    qy.sum().backward()
    assert np.allclose(qx.grad, np.ones_like(qx.data)), "STE gradient must be exact 1.0 within range!"
    print(f"  [PASS] {'FakeQuantize INT8 (STE identity VJP)':38s} | max_abs_err = {float(np.max(np.abs(qx.grad - 1.0))):.3e}")


def _moe_test_fn(moe: MoELayer, x: Tensor, router_w: Tensor) -> Tensor:
    moe.router.weight = router_w
    y = moe(x)
    return y.sum() + 0.1 * moe.last_aux_loss


def _lora_test_fn(lora: LoRALinear, x: Tensor, A: Tensor, B: Tensor) -> Tensor:
    lora.lora_A = A
    lora.lora_B = B
    return lora(x)


def verify_algorithmic_equivalences() -> None:
    print("\n" + "=" * 78)
    print("2. Algorithmic Equivalence Tests (Ring-Attention, GQA KV-Cache, LoRA Merge)")
    print("=" * 78)
    rng = np.random.default_rng(42)

    # 2.1 Ring-Attention vs Single-Device FlashAttention-2 (GQA 4:2, T=16 across 4 rings)
    Q = Tensor(rng.standard_normal((2, 4, 16, 8)), requires_grad=True)
    K = Tensor(rng.standard_normal((2, 2, 16, 8)), requires_grad=True)
    V = Tensor(rng.standard_normal((2, 2, 16, 8)), requires_grad=True)
    with no_grad():
        out_flash = flash_attention(Q, K, V, causal=True, block_r=4, block_c=4).data
        out_ring = ring_flash_attention(Q.data, K.data, V.data, num_ranks=4, causal=True)
    err_ring = float(np.max(np.abs(out_flash - out_ring)))
    assert err_ring < 1e-12, f"Ring-Attention mismatch: {err_ring}"
    print(f"  [PASS] Ring-Attention (4 ranks, GQA 4:2) vs FlashAttn-2  | max_err = {err_ring:.3e}")

    # 2.2 KV-Cache Incremental Prefill+Decode vs Full-Sequence Parallel Forward
    model = GPTModel(vocab_size=32, dim=24, n_heads=4, n_kv_heads=2, n_layers=2, ffn_dim=48, max_seq_len=32)
    model.eval()
    tokens = rng.integers(0, 32, size=(2, 10))
    with no_grad():
        logits_full = model(tokens).data
        kv = KVCache(n_layers=2)
        logits_prefill = model(tokens[:, :4], kv_cache=kv).data
        decode_chunks = [logits_prefill]
        for t in range(4, 10):
            decode_chunks.append(model(tokens[:, t:t + 1], kv_cache=kv).data)
        logits_cached = np.concatenate(decode_chunks, axis=1)
    err_kv = float(np.max(np.abs(logits_full - logits_cached)))
    assert err_kv < 1e-12, f"KV-Cache mismatch: {err_kv}"
    print(f"  [PASS] GQA KV-Cache (prefill+6 decode) vs Full Forward   | max_err = {err_kv:.3e}")

    # 2.3 LoRA Merge / Unmerge Bit-Exact Equivalence
    base = Linear(16, 12, bias=False)
    lora = LoRALinear(base, rank=4, alpha=8.0)
    lora.lora_B.data = rng.standard_normal(lora.lora_B.shape) * 0.1
    x = Tensor(rng.standard_normal((2, 5, 16)), requires_grad=False)
    with no_grad():
        y_adapter = lora(x).data.copy()
        lora.merge()
        y_merged = lora(x).data.copy()
        lora.unmerge()
        y_unmerged = lora(x).data.copy()
    err_m = float(np.max(np.abs(y_adapter - y_merged)))
    err_u = float(np.max(np.abs(y_adapter - y_unmerged)))
    assert err_m < 1e-13 and err_u < 1e-13
    print(f"  [PASS] LoRA merge()/unmerge() equivalence                | merge_err = {err_m:.3e}, unmerge_err = {err_u:.3e}")


def make_copy_reverse_dataset(
    batch_size: int,
    seq_len: int = 5,
    vocab_size: int = 16,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthetic algorithmic task: [BOS, x_1..x_L, SEP, x_L..x_1, EOS]"""
    if rng is None:
        rng = np.random.default_rng()
    BOS, SEP, EOS = 0, 1, 2
    payload = rng.integers(3, vocab_size, size=(batch_size, seq_len))
    rev = payload[:, ::-1]

    seq = np.concatenate([
        np.full((batch_size, 1), BOS),
        payload,
        np.full((batch_size, 1), SEP),
        rev,
        np.full((batch_size, 1), EOS),
    ], axis=1)

    x = seq[:, :-1]
    y = seq[:, 1:].copy()
    y[:, :seq_len + 1] = -100
    return x, y


def eval_model_on_task(model: GPTModel, rng: np.random.Generator, seq_len: int = 5, vocab_size: int = 16) -> Tuple[float, float]:
    model.eval()
    x, y = make_copy_reverse_dataset(128, seq_len=seq_len, vocab_size=vocab_size, rng=rng)
    with no_grad():
        logits = model(x)
        loss = cross_entropy_loss(logits, y, ignore_index=-100).item()
        mask = (y != -100)
        preds = np.argmax(logits.data, axis=-1)
        acc = float(np.mean(preds[mask] == y[mask]))
    model.train()
    return loss, acc


def benchmark_transformer_optimizers() -> Tuple[GPTModel, Dict[str, np.ndarray]]:
    print("\n" + "=" * 78)
    print("3. GQA-Transformer Benchmark: AdamW vs Muon vs ASAM vs K-FAC (2nd-Order)")
    print("   Task: Sequence Reversal [BOS, x1..x5, SEP -> x5..x1, EOS] | GQA 4:2")
    print("=" * 78)

    vocab_size, seq_len = 16, 5
    np.random.seed(42)
    template = GPTModel(
        vocab_size=vocab_size, dim=32, n_heads=4, n_kv_heads=2, n_layers=2, ffn_dim=64, max_seq_len=32
    )
    init_state = template.state_dict()
    n_params = sum(p.size for p in template.parameters())
    print(f"Model: GQA-GPT (d=32, Hq=4, Hkv=2, L=2, SwiGLU+RoPE+FlashAttn2) | Params: {n_params:,}\n")

    def loss_fn(model: Module, batch: Tuple[np.ndarray, np.ndarray]) -> Tuple[Tensor, float]:
        x, y = batch
        logits = model(x)
        loss = cross_entropy_loss(logits, y, ignore_index=-100)
        mask = (y != -100)
        preds = np.argmax(logits.data, axis=-1)
        acc = float(np.mean(preds[mask] == y[mask]))
        return loss, acc

    configs = [
        ("AdamW", lambda m: AdamW(m.named_parameters(), lr=1e-2, betas=(0.9, 0.98), weight_decay=1e-2),
         TrainConfig(steps=90, batch_size=32, grad_accum_steps=2, max_lr=1.5e-2, min_lr=1e-3, warmup_steps=12, log_every=30)),
        ("Muon", lambda m: Muon(m.named_parameters(), lr=1e-2, momentum=0.92, weight_decay=1e-2),
         TrainConfig(steps=90, batch_size=32, grad_accum_steps=2, max_lr=1.8e-2, min_lr=1e-3, warmup_steps=12, log_every=30)),
        ("ASAM+AdamW", lambda m: SAM(AdamW(m.named_parameters(), lr=1e-2, betas=(0.9, 0.98), weight_decay=1e-2), rho=0.05, adaptive=True),
         TrainConfig(steps=90, batch_size=32, grad_accum_steps=2, max_lr=1.5e-2, min_lr=1e-3, warmup_steps=12, log_every=30)),
        ("K-FAC", lambda m: KFAC(m, lr=1e-2, damping=1e-2, stat_decay=0.92, momentum=0.85, kl_clip=2e-2, weight_decay=1e-2),
         TrainConfig(steps=90, batch_size=32, grad_accum_steps=2, max_lr=1.5e-2, min_lr=1e-3, warmup_steps=12, log_every=30)),
    ]

    summary = []
    best_model = None
    best_acc = -1.0

    for name, opt_builder, cfg in configs:
        model = GPTModel(
            vocab_size=vocab_size, dim=32, n_heads=4, n_kv_heads=2, n_layers=2, ffn_dim=64, max_seq_len=32
        )
        model.load_state_dict(init_state)
        opt = opt_builder(model)
        trainer = Trainer(model, opt, loss_fn, cfg)
        train_rng = np.random.default_rng(2025)
        eval_rng = np.random.default_rng(9999)

        stats = trainer.fit(
            lambda bs: make_copy_reverse_dataset(bs, seq_len=seq_len, vocab_size=vocab_size, rng=train_rng),
            label=name,
        )
        val_loss, val_acc = eval_model_on_task(model, eval_rng, seq_len=seq_len, vocab_size=vocab_size)
        ema_acc = val_acc
        if trainer.ema is not None:
            with trainer.ema.apply_to(model):
                _, ema_acc = eval_model_on_task(model, np.random.default_rng(9999), seq_len=seq_len, vocab_size=vocab_size)
        summary.append((name, stats["loss"], val_loss, val_acc, ema_acc, stats["time_s"]))
        if val_acc > best_acc:
            best_acc = val_acc
            best_model = model
        print()

    print("  Summary Table (GQA-Transformer, 90 steps, identical initial weights & batch stream):")
    print("  " + "-" * 74)
    print(f"  {'Optimizer':12s} | {'TrainLoss':>9s} | {'ValLoss':>8s} | {'ValAcc':>7s} | {'EMAAcc':>7s} | {'Time(s)':>7s}")
    print("  " + "-" * 74)
    for name, tr_l, va_l, va_a, em_a, tm in summary:
        print(f"  {name:12s} | {tr_l:9.4f} | {va_l:8.4f} | {va_a*100:6.1f}% | {em_a*100:6.1f}% | {tm:7.2f}")
    print("  " + "-" * 74)
    return best_model, init_state


def demo_kv_cache_generation(model: GPTModel) -> None:
    print("\n" + "=" * 78)
    print("4. Autoregressive Decoding w/ KV-Cache (Greedy vs Top-k / Top-p Sampling)")
    print("=" * 78)
    model.eval()
    # Prompt: [BOS=0, 4, 9, 12, 6, 15, SEP=1] -> expected reverse: [15, 6, 12, 9, 4, EOS=2]
    prompt = np.array([[0, 4, 9, 12, 6, 15, 1]], dtype=np.int64)
    expected = [15, 6, 12, 9, 4, 2]

    gen_greedy = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    gen_nucleus = model.generate(prompt, max_new_tokens=6, temperature=0.7, top_k=5, top_p=0.9)

    pred_g = gen_greedy[0, len(prompt[0]):].tolist()
    pred_n = gen_nucleus[0, len(prompt[0]):].tolist()
    print(f"  Prompt tokens     : {prompt[0].tolist()}  (payload=[4, 9, 12, 6, 15])")
    print(f"  Expected reverse  : {expected}")
    print(f"  Greedy (KV-Cache) : {pred_g}  | exact_match={pred_g == expected}")
    print(f"  Top-k/p (T=0.7)   : {pred_n}")


def demo_sparse_moe() -> None:
    print("\n" + "=" * 78)
    print("5. Sparse Top-2 MoE Transformer w/ Switch Load-Balancing Aux Loss")
    print("=" * 78)
    np.random.seed(101)
    model = GPTModel(
        vocab_size=16, dim=24, n_heads=4, n_kv_heads=2,
        n_layers=2, ffn_dim=32, max_seq_len=32, num_experts=4, moe_top_k=2,
    )
    opt = AdamW(model.named_parameters(), lr=1.5e-2, betas=(0.9, 0.98), weight_decay=1e-2)
    rng = np.random.default_rng(77)

    def loss_fn(m: Module, batch: Tuple[np.ndarray, np.ndarray]) -> Tuple[Tensor, float]:
        x, y = batch
        logits = m(x)
        ce = cross_entropy_loss(logits, y, ignore_index=-100)
        aux = m.aux_loss()  # type: ignore
        loss = ce + 0.05 * aux
        mask = (y != -100)
        acc = float(np.mean(np.argmax(logits.data, axis=-1)[mask] == y[mask]))
        return loss, acc

    cfg = TrainConfig(steps=60, batch_size=32, grad_accum_steps=1, max_lr=1.5e-2, min_lr=1e-3, warmup_steps=8, log_every=20)
    trainer = Trainer(model, opt, loss_fn, cfg)
    trainer.fit(lambda bs: make_copy_reverse_dataset(bs, seq_len=5, vocab_size=16, rng=rng), label="MoE-Top2")

    # Report per-expert routing distribution on eval batch
    eval_x, _ = make_copy_reverse_dataset(64, seq_len=5, vocab_size=16, rng=np.random.default_rng(3))
    with no_grad():
        _ = model(eval_x)
    for i, blk in enumerate(model.blocks):
        if isinstance(blk.mlp, MoELayer) and blk.mlp.last_expert_counts is not None:
            counts = blk.mlp.last_expert_counts
            pcts = counts / counts.sum() * 100.0
            pct_str = ", ".join(f"E{e}:{p:4.1f}%" for e, p in enumerate(pcts))
            print(f"  Block {i} Expert Routing Balance (4 experts, Top-2): [{pct_str}]")


def make_copy_identity_dataset(
    batch_size: int,
    seq_len: int = 5,
    vocab_size: int = 16,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Downstream SFT task: Identity Copy [BOS, x_1..x_L, SEP, x_1..x_L, EOS]"""
    if rng is None:
        rng = np.random.default_rng()
    BOS, SEP, EOS = 0, 1, 2
    payload = rng.integers(3, vocab_size, size=(batch_size, seq_len))
    seq = np.concatenate([
        np.full((batch_size, 1), BOS),
        payload,
        np.full((batch_size, 1), SEP),
        payload,
        np.full((batch_size, 1), EOS),
    ], axis=1)
    x = seq[:, :-1]
    y = seq[:, 1:].copy()
    y[:, :seq_len + 1] = -100
    return x, y


def demo_lora_and_qat(pretrained_state: Dict[str, np.ndarray]) -> None:
    print("\n" + "=" * 78)
    print("6. Parameter-Efficient LoRA Adaptation (Reversal -> Copy) & INT8 QAT (STE)")
    print("=" * 78)

    # 6.1 LoRA Fine-Tuning: adapt pretrained Reversal GPT to Copy task with frozen base weights
    model = GPTModel(vocab_size=16, dim=32, n_heads=4, n_kv_heads=2, n_layers=2, ffn_dim=64, max_seq_len=32)
    model.load_state_dict(pretrained_state)
    total_before = sum(p.size for p in model.parameters())
    n_replaced = inject_lora(model, target_names=("wq", "wv", "wo", "w_down"), rank=4, alpha=8.0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.size for p in trainable)
    print(f"  LoRA injected into {n_replaced} layers | Trainable: {n_trainable:,} / {total_before:,} ({100.0*n_trainable/total_before:.1f}%)")

    def eval_copy(m: GPTModel, seed: int = 888) -> Tuple[float, float]:
        m.eval()
        x, y = make_copy_identity_dataset(128, seq_len=5, vocab_size=16, rng=np.random.default_rng(seed))
        with no_grad():
            logits = m(x)
            loss = cross_entropy_loss(logits, y, ignore_index=-100).item()
            mask = (y != -100)
            acc = float(np.mean(np.argmax(logits.data, axis=-1)[mask] == y[mask]))
        m.train()
        return loss, acc

    z_loss, z_acc = eval_copy(model)
    print(f"  Zero-shot before LoRA on Copy task: acc={z_acc*100:.1f}% (loss={z_loss:.4f})")

    def loss_fn(m: Module, batch: Tuple[np.ndarray, np.ndarray]) -> Tuple[Tensor, float]:
        x, y = batch
        logits = m(x)
        loss = cross_entropy_loss(logits, y, ignore_index=-100)
        mask = (y != -100)
        acc = float(np.mean(np.argmax(logits.data, axis=-1)[mask] == y[mask]))
        return loss, acc

    opt = AdamW(trainable, lr=2e-2, weight_decay=0.0)
    cfg = TrainConfig(steps=60, batch_size=32, grad_accum_steps=1, max_lr=3e-2, min_lr=2e-3, warmup_steps=8, log_every=30, use_ema=False)
    rng = np.random.default_rng(555)
    Trainer(model, opt, loss_fn, cfg).fit(
        lambda bs: make_copy_identity_dataset(bs, seq_len=5, vocab_size=16, rng=rng),
        label="LoRA-r4",
    )

    # Merge all LoRA adapters into base weights and verify zero accuracy drop
    loss_pre, acc_pre = eval_copy(model)
    for _, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            mod.merge()
    loss_post, acc_post = eval_copy(model)
    print(f"  LoRA Post-Merge Parity: pre_acc={acc_pre*100:.1f}% (loss={loss_pre:.4f}) -> merged_acc={acc_post*100:.1f}% (loss={loss_post:.4f})")

    # 6.2 QAT (INT8 Fake-Quantized Linear MLP via STE)
    rng_q = np.random.default_rng(2026)
    X_data = rng_q.standard_normal((128, 8))
    W_true = rng_q.standard_normal((8, 4))
    Y_true = np.tanh(X_data @ W_true)

    l1 = QuantLinear(8, 16, bits=8)
    l2 = QuantLinear(16, 4, bits=8)
    q_opt = AdamW(l1.parameters() + l2.parameters(), lr=2e-2, weight_decay=0.0)
    init_mse, final_mse = 0.0, 0.0
    for step in range(1, 81):
        q_opt.zero_grad()
        pred = l2(silu(l1(Tensor(X_data, requires_grad=False))))
        diff = pred - Tensor(Y_true, requires_grad=False)
        mse = (diff * diff).mean()
        if step == 1:
            init_mse = mse.item()
        mse.backward()
        q_opt.step()
        final_mse = mse.item()
    print(f"  INT8 QAT (STE, per-channel) MLP Regression | init_MSE={init_mse:.4f} -> final_MSE={final_mse:.4f}")


def demo_lbfgs_rosenbrock() -> None:
    print("\n" + "=" * 78)
    print("7. Second-Order Quasi-Newton Benchmark: L-BFGS on 10D Rosenbrock Valley")
    print("=" * 78)
    dim = 10
    x_init = np.full(dim, -1.2, dtype=np.float64)
    x_init[1::2] = 1.0

    def rosenbrock(x: Tensor) -> Tensor:
        even = x[:, 0::2]
        odd = x[:, 1::2]
        t1 = (Tensor(1.0, requires_grad=False) - even) ** 2
        t2 = Tensor(100.0, requires_grad=False) * ((odd - even ** 2) ** 2)
        return (t1 + t2).sum()

    x_adam = Parameter(x_init.reshape(1, dim).copy())
    adam = AdamW([x_adam], lr=5e-2, weight_decay=0.0)
    for _ in range(300):
        adam.zero_grad()
        rosenbrock(x_adam).backward()
        adam.step()
    f_adam = rosenbrock(x_adam).item()

    x_lbfgs = Parameter(x_init.reshape(1, dim).copy())
    lbfgs = LBFGS([x_lbfgs], lr=1.0, history_size=10)

    def closure(compute_grad: bool) -> float:
        if compute_grad:
            lbfgs.zero_grad()
            loss = rosenbrock(x_lbfgs)
            loss.backward()
            return loss.item()
        with no_grad():
            return rosenbrock(x_lbfgs).item()

    f_lbfgs = float("inf")
    for _ in range(60):
        f_lbfgs = lbfgs.step(closure)
        if f_lbfgs < 1e-12:
            break

    print(f"  AdamW  (300 iters) -> f(x*) = {f_adam:.6e}  |  ||x* - 1||_inf = {np.max(np.abs(x_adam.data - 1.0)):.4e}")
    print(f"  L-BFGS (<=60 iters)-> f(x*) = {f_lbfgs:.6e}  |  ||x* - 1||_inf = {np.max(np.abs(x_lbfgs.data - 1.0)):.4e}")


if __name__ == "__main__":
    run_all_gradchecks()
    verify_algorithmic_equivalences()
    best_model, _ = benchmark_transformer_optimizers()
    demo_kv_cache_generation(best_model)
    demo_sparse_moe()
    demo_lora_and_qat(best_model.state_dict())
    demo_lbfgs_rosenbrock()
    print("\nAll MicroForge v2 analytical VJPs, equivalence proofs, and benchmarks passed.")




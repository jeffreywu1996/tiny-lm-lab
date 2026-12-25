"""Analytical forward/backward Transformer ops with explicit typed contracts.

`linear_forward` / `linear_backward` is a complete worked reference.
The remaining four ops (`rmsnorm`, `log_softmax_cross_entropy`, `swiglu`,
`scaled_dot_product_attention`) are Week 1-2 lab exercises verified by
`tests/test_week1_labs.py` against float64 central finite differences and
`torch.autograd`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


# ---------------------------------------------------------------------------
# Worked Reference: Linear projection y = x @ W.T + b
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearCache:
    x: FloatArray
    weight: FloatArray
    has_bias: bool


@dataclass(frozen=True)
class LinearGrads:
    dx: FloatArray
    dweight: FloatArray
    dbias: FloatArray | None


def linear_forward(
    x: FloatArray,
    weight: FloatArray,
    bias: FloatArray | None = None,
) -> tuple[FloatArray, LinearCache]:
    """Compute affine projection ``y = x @ weight.T + bias``.

    Shapes:
        x:      (*batch, d_in)
        weight: (d_out, d_in)
        bias:   (d_out,) or None
        y:      (*batch, d_out)
    """
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"Expected x.shape[-1] == weight.shape[1], got {x.shape} vs {weight.shape}"
        )
    out = x @ weight.T
    if bias is not None:
        if bias.shape != (weight.shape[0],):
            raise ValueError(f"Expected bias shape {(weight.shape[0],)}, got {bias.shape}")
        out = out + bias
    return out, LinearCache(x=x, weight=weight, has_bias=bias is not None)


def linear_backward(grad_output: FloatArray, cache: LinearCache) -> LinearGrads:
    """Analytical backward pass for ``y = x @ W.T + b``.

    Derivation (flattening leading batch dims to N):
        dL/dX = (dL/dY) @ W               -> (*batch, d_in)
        dL/dW = (dL/dY_2d).T @ X_2d       -> (d_out, d_in)
        dL/db = sum_{n} (dL/dY_2d)_n      -> (d_out,)
    """
    x_2d = cache.x.reshape(-1, cache.x.shape[-1])
    dy_2d = grad_output.reshape(-1, grad_output.shape[-1])

    dx = (dy_2d @ cache.weight).reshape(cache.x.shape)
    dweight = dy_2d.T @ x_2d
    dbias = dy_2d.sum(axis=0) if cache.has_bias else None
    return LinearGrads(dx=dx, dweight=dweight, dbias=dbias)


# ---------------------------------------------------------------------------
# Lab 1: RMSNorm
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RMSNormCache:
    x: FloatArray
    weight: FloatArray
    inv_rms: FloatArray


@dataclass(frozen=True)
class RMSNormGrads:
    dx: FloatArray
    dweight: FloatArray


def rmsnorm_forward(
    x: FloatArray,
    weight: FloatArray,
    eps: float = 1e-6,
) -> tuple[FloatArray, RMSNormCache]:
    """Compute ``y = (x / sqrt(mean(x^2, axis=-1) + eps)) * weight``.

    Shapes:
        x:      (*batch, d)
        weight: (d,)
        y:      (*batch, d)
    """
    raise NotImplementedError("Week 1 Lab 1: derive and implement rmsnorm_forward")


def rmsnorm_backward(grad_output: FloatArray, cache: RMSNormCache) -> RMSNormGrads:
    """Analytical backward pass for RMSNorm."""
    raise NotImplementedError("Week 1 Lab 1: derive and implement rmsnorm_backward")


# ---------------------------------------------------------------------------
# Lab 2: Fused Log-Softmax Cross-Entropy Loss
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossEntropyCache:
    probs: FloatArray
    targets: IntArray


def log_softmax_cross_entropy_forward(
    logits: FloatArray,
    targets: IntArray,
) -> tuple[float, CrossEntropyCache]:
    """Compute numerically stable mean cross-entropy loss.

    Shapes:
        logits:  (N, V)
        targets: (N,) integer class indices in [0, V)
        loss:    scalar float
    """
    raise NotImplementedError(
        "Week 1 Lab 2: derive and implement log_softmax_cross_entropy_forward"
    )


def log_softmax_cross_entropy_backward(
    grad_output: float,
    cache: CrossEntropyCache,
) -> FloatArray:
    """Analytical backward pass returning dL/dlogits of shape (N, V)."""
    raise NotImplementedError(
        "Week 1 Lab 2: derive and implement log_softmax_cross_entropy_backward"
    )


# ---------------------------------------------------------------------------
# Lab 3: SwiGLU MLP Block
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SwiGLUCache:
    x: FloatArray
    w_gate: FloatArray
    w_up: FloatArray
    w_down: FloatArray
    gate_pre: FloatArray
    up_out: FloatArray
    sigmoid_gate: FloatArray
    hidden: FloatArray


@dataclass(frozen=True)
class SwiGLUGrads:
    dx: FloatArray
    dw_gate: FloatArray
    dw_up: FloatArray
    dw_down: FloatArray


def swiglu_forward(
    x: FloatArray,
    w_gate: FloatArray,
    w_up: FloatArray,
    w_down: FloatArray,
) -> tuple[FloatArray, SwiGLUCache]:
    """Compute ``y = (SiLU(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T``.

    Shapes:
        x:      (*batch, d_in)
        w_gate: (d_hidden, d_in)
        w_up:   (d_hidden, d_in)
        w_down: (d_in, d_hidden)
        y:      (*batch, d_in)
    """
    raise NotImplementedError("Week 2 Lab 3: derive and implement swiglu_forward")


def swiglu_backward(grad_output: FloatArray, cache: SwiGLUCache) -> SwiGLUGrads:
    """Analytical backward pass for SwiGLU."""
    raise NotImplementedError("Week 2 Lab 3: derive and implement swiglu_backward")


# ---------------------------------------------------------------------------
# Lab 4: Causal Scaled Dot-Product Attention
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SDPACache:
    q: FloatArray
    k: FloatArray
    v: FloatArray
    probs: FloatArray
    scale: float


@dataclass(frozen=True)
class SDPAGrads:
    dq: FloatArray
    dk: FloatArray
    dv: FloatArray


def scaled_dot_product_attention_forward(
    q: FloatArray,
    k: FloatArray,
    v: FloatArray,
    *,
    is_causal: bool = True,
) -> tuple[FloatArray, SDPACache]:
    """Compute scaled dot-product attention ``softmax(Q @ K.T / sqrt(d_k) + M) @ V``.

    Shapes:
        q, k, v: (B, H, T, d_k)
        out:     (B, H, T, d_k)
    """
    raise NotImplementedError(
        "Week 2 Lab 4: derive and implement scaled_dot_product_attention_forward"
    )


def scaled_dot_product_attention_backward(
    grad_output: FloatArray,
    cache: SDPACache,
) -> SDPAGrads:
    """Analytical backward pass returning (dQ, dK, dV)."""
    raise NotImplementedError(
        "Week 2 Lab 4: derive and implement scaled_dot_product_attention_backward"
    )

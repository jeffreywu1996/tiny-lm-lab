"""Deterministic gradient verification helpers (central finite-diff + assertions)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def numerical_gradient(
    fn: Callable[[FloatArray], float],
    x: FloatArray,
    *,
    eps: float = 1e-6,
) -> FloatArray:
    """Compute central finite-difference gradient of scalar-valued ``fn`` at ``x``."""
    x_arr = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x_arr, dtype=np.float64)

    it = np.nditer(x_arr, flags=["multi_index"], op_flags=["readonly"])
    while not it.finished:
        idx = it.multi_index
        x_pos = x_arr.copy()
        x_neg = x_arr.copy()
        x_pos[idx] += eps
        x_neg[idx] -= eps
        grad[idx] = (fn(x_pos) - fn(x_neg)) / (2.0 * eps)
        it.iternext()
    return grad


def assert_grad_close(
    analytical: FloatArray,
    reference: FloatArray,
    *,
    name: str,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    """Assert analytical gradient matches reference within tight float64 tolerances."""
    a = np.asarray(analytical, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if a.shape != r.shape:
        raise AssertionError(
            f"[{name}] shape mismatch: analytical {a.shape} != reference {r.shape}"
        )
    if not np.all(np.isfinite(a)):
        raise AssertionError(f"[{name}] analytical gradient contains non-finite values")
    if not np.allclose(a, r, atol=atol, rtol=rtol):
        diff = np.abs(a - r)
        max_abs = float(diff.max())
        max_rel = float((diff / np.maximum(np.abs(r), 1e-12)).max())
        raise AssertionError(
            f"[{name}] gradient mismatch: max_abs={max_abs:.3e}, max_rel={max_rel:.3e} "
            f"(atol={atol:.1e}, rtol={rtol:.1e})"
        )

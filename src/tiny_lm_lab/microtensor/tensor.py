"""Minimal reverse-mode autograd engine over NumPy arrays.

Uses float64 by default so analytical backward passes can be verified cleanly
against central finite differences (eps=1e-6, atol=1e-6).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def unbroadcast_grad(grad: FloatArray, target_shape: tuple[int, ...]) -> FloatArray:
    """Reduce a broadcasted upstream gradient back to ``target_shape``."""
    out = np.asarray(grad, dtype=np.float64)
    if target_shape == ():
        return np.asarray(out.sum(), dtype=np.float64)

    while out.ndim > len(target_shape):
        out = out.sum(axis=0)

    for axis, dim in enumerate(target_shape):
        if dim == 1 and out.shape[axis] != 1:
            out = out.sum(axis=axis, keepdims=True)

    if out.shape != target_shape:
        raise ValueError(f"Cannot unbroadcast gradient of shape {grad.shape} to {target_shape}")
    return out


class Tensor:
    """Reverse-mode autodiff node wrapping a float64 NumPy ndarray."""

    def __init__(
        self,
        data: ArrayLike,
        *,
        requires_grad: bool = False,
        _parents: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        self.data: FloatArray = np.asarray(data, dtype=np.float64)
        self.requires_grad: bool = requires_grad
        self.grad: FloatArray | None = None
        self._parents: tuple[Tensor, ...] = _parents
        self._op: str = _op
        self._backward: Callable[[FloatArray], None] = lambda _g: None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    def zero_grad(self) -> None:
        self.grad = None

    def _accumulate_grad(self, grad: FloatArray) -> None:
        if not self.requires_grad:
            return
        reduced = unbroadcast_grad(grad, self.shape)
        if self.grad is None:
            self.grad = reduced.copy()
        else:
            self.grad = self.grad + reduced

    @staticmethod
    def _ensure_tensor(other: Tensor | ArrayLike) -> Tensor:
        return other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)

    def backward(self, grad: ArrayLike | None = None) -> None:
        """Run reverse-mode autodiff from this node through its DAG."""
        if grad is None:
            if self.size != 1:
                raise ValueError(
                    f"backward() without explicit grad requires a scalar tensor, got {self.shape}"
                )
            upstream = np.ones_like(self.data, dtype=np.float64)
        else:
            upstream = np.asarray(grad, dtype=np.float64)
            if upstream.shape != self.shape:
                raise ValueError(
                    f"Upstream grad shape {upstream.shape} does not match tensor shape {self.shape}"
                )

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build_topo(node: Tensor) -> None:
            nid = id(node)
            if nid in visited:
                return
            visited.add(nid)
            for parent in node._parents:
                build_topo(parent)
            topo.append(node)

        build_topo(self)
        self._accumulate_grad(upstream)

        for node in reversed(topo):
            if node.grad is not None:
                node._backward(node.grad)

    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        out = Tensor(
            self.data + rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
            _parents=(self, rhs),
            _op="add",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g)
            rhs._accumulate_grad(g)

        out._backward = _backward
        return out

    def __radd__(self, other: Tensor | ArrayLike) -> Tensor:
        return self._ensure_tensor(other) + self

    def __neg__(self) -> Tensor:
        out = Tensor(
            -self.data,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="neg",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(-g)

        out._backward = _backward
        return out

    def __sub__(self, other: Tensor | ArrayLike) -> Tensor:
        return self + (-self._ensure_tensor(other))

    def __rsub__(self, other: Tensor | ArrayLike) -> Tensor:
        return self._ensure_tensor(other) - self

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        out = Tensor(
            self.data * rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
            _parents=(self, rhs),
            _op="mul",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g * rhs.data)
            rhs._accumulate_grad(g * self.data)

        out._backward = _backward
        return out

    def __rmul__(self, other: Tensor | ArrayLike) -> Tensor:
        return self._ensure_tensor(other) * self

    def __truediv__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        return self * (rhs**-1.0)

    def __rtruediv__(self, other: Tensor | ArrayLike) -> Tensor:
        return self._ensure_tensor(other) * (self**-1.0)

    def __pow__(self, exponent: float) -> Tensor:
        if not isinstance(exponent, (int, float)):
            raise TypeError("Tensor power only supports scalar int/float exponents")
        out = Tensor(
            self.data**exponent,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op=f"pow({exponent})",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g * exponent * (self.data ** (exponent - 1.0)))

        out._backward = _backward
        return out

    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        rhs = self._ensure_tensor(other)
        if self.ndim < 2 or rhs.ndim < 2:
            raise ValueError(f"Tensor matmul requires ndim >= 2, got {self.shape} @ {rhs.shape}")
        out = Tensor(
            self.data @ rhs.data,
            requires_grad=self.requires_grad or rhs.requires_grad,
            _parents=(self, rhs),
            _op="matmul",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g @ rhs.data.swapaxes(-1, -2))
            rhs._accumulate_grad(self.data.swapaxes(-1, -2) @ g)

        out._backward = _backward
        return out

    def exp(self) -> Tensor:
        exp_val = np.exp(self.data)
        out = Tensor(
            exp_val,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="exp",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g * exp_val)

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = Tensor(
            np.log(self.data),
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="log",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g / self.data)

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        mask = (self.data > 0).astype(np.float64)
        out = Tensor(
            self.data * mask,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="relu",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g * mask)

        out._backward = _backward
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="sum",
        )

        def _backward(g: FloatArray) -> None:
            expanded = g
            if not keepdims and axis is not None:
                axes = (axis,) if isinstance(axis, int) else axis
                norm_axes = sorted(a % self.ndim for a in axes)
                for ax in norm_axes:
                    expanded = np.expand_dims(expanded, axis=ax)
            self._accumulate_grad(np.broadcast_to(expanded, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        if axis is None:
            denom = float(self.size)
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            denom = float(np.prod([self.shape[a] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / denom)

    def reshape(self, *shape: int) -> Tensor:
        out = Tensor(
            self.data.reshape(*shape),
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="reshape",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g.reshape(self.shape))

        out._backward = _backward
        return out

    def transpose(self, *axes: int) -> Tensor:
        perm = axes if axes else tuple(reversed(range(self.ndim)))
        inv_perm = tuple(int(i) for i in np.argsort(perm))
        out = Tensor(
            self.data.transpose(perm),
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="transpose",
        )

        def _backward(g: FloatArray) -> None:
            self._accumulate_grad(g.transpose(inv_perm))

        out._backward = _backward
        return out

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op={self._op!r}, requires_grad={self.requires_grad})"

    def __eq__(self, other: Any) -> bool:  # pragma: no cover - identity check
        return self is other

    def __hash__(self) -> int:
        return id(self)

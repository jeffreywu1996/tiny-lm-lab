"""Core tests for the reverse-mode Tensor engine and worked `linear` reference."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tiny_lm_lab.microtensor import (
    Tensor,
    assert_grad_close,
    linear_backward,
    linear_forward,
    numerical_gradient,
)


def test_diamond_dag_accumulates_gradients() -> None:
    x_np = np.array([[1.5, -2.0], [0.5, 3.0]], dtype=np.float64)
    x = Tensor(x_np, requires_grad=True)
    # Diamond graph: x feeds two distinct paths that recombine.
    a = x * x
    b = 3.0 * x
    loss = (a + b).sum()
    loss.backward()

    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    (x_t * x_t + 3.0 * x_t).sum().backward()

    assert x.grad is not None
    assert x_t.grad is not None
    assert_grad_close(x.grad, x_t.grad.numpy(), name="diamond_dx")


def test_broadcasting_and_reduction_gradients() -> None:
    rng = np.random.default_rng(0)
    a_np = rng.normal(size=(2, 3, 4))
    b_np = rng.normal(size=(1, 4))
    c_np = rng.normal(size=(3, 1))

    a = Tensor(a_np, requires_grad=True)
    b = Tensor(b_np, requires_grad=True)
    c = Tensor(c_np, requires_grad=True)
    loss = ((a + b) * c).mean()
    loss.backward()

    a_t = torch.tensor(a_np, requires_grad=True)
    b_t = torch.tensor(b_np, requires_grad=True)
    c_t = torch.tensor(c_np, requires_grad=True)
    ((a_t + b_t) * c_t).mean().backward()

    assert a.grad is not None and b.grad is not None and c.grad is not None
    assert a_t.grad is not None and b_t.grad is not None and c_t.grad is not None
    assert_grad_close(a.grad, a_t.grad.numpy(), name="broadcast_da")
    assert_grad_close(b.grad, b_t.grad.numpy(), name="broadcast_db")
    assert_grad_close(c.grad, c_t.grad.numpy(), name="broadcast_dc")


def test_batched_matmul_exp_log_transpose_gradients() -> None:
    rng = np.random.default_rng(1)
    x_np = rng.normal(scale=0.5, size=(2, 3, 4))
    w_np = rng.normal(scale=0.5, size=(2, 5, 4))

    x = Tensor(x_np, requires_grad=True)
    w = Tensor(w_np, requires_grad=True)
    scores = x @ w.transpose(0, 2, 1)
    # Softplus-like smooth composition exercising exp, log, reshape, and sum.
    loss = ((scores.exp() + 1.0).log().reshape(2, 15)).sum()
    loss.backward()

    x_t = torch.tensor(x_np, requires_grad=True)
    w_t = torch.tensor(w_np, requires_grad=True)
    scores_t = x_t @ w_t.transpose(1, 2)
    (torch.log(torch.exp(scores_t) + 1.0).reshape(2, 15)).sum().backward()

    assert x.grad is not None and w.grad is not None
    assert x_t.grad is not None and w_t.grad is not None
    assert_grad_close(x.grad, x_t.grad.numpy(), name="batched_matmul_dx")
    assert_grad_close(w.grad, w_t.grad.numpy(), name="batched_matmul_dw")


@pytest.mark.parametrize("shape", [(4, 6), (2, 3, 6)])
@pytest.mark.parametrize("use_bias", [True, False])
def test_linear_forward_backward_parity(shape: tuple[int, ...], use_bias: bool) -> None:
    rng = np.random.default_rng(42)
    d_in, d_out = shape[-1], 5
    x_np = rng.normal(size=shape)
    w_np = rng.normal(size=(d_out, d_in))
    b_np = rng.normal(size=(d_out,)) if use_bias else None
    upstream = rng.normal(size=(*shape[:-1], d_out))

    out, cache = linear_forward(x_np, w_np, b_np)
    grads = linear_backward(upstream, cache)

    # 1. Verify against PyTorch autograd
    x_t = torch.tensor(x_np, requires_grad=True)
    w_t = torch.tensor(w_np, requires_grad=True)
    b_t = torch.tensor(b_np, requires_grad=True) if b_np is not None else None
    out_t = F.linear(x_t, w_t, b_t)
    assert_grad_close(out, out_t.detach().numpy(), name="linear_forward")

    (out_t * torch.tensor(upstream)).sum().backward()
    assert x_t.grad is not None and w_t.grad is not None
    assert_grad_close(grads.dx, x_t.grad.numpy(), name="linear_dx_torch")
    assert_grad_close(grads.dweight, w_t.grad.numpy(), name="linear_dw_torch")

    # 2. Verify against central finite differences
    num_dx = numerical_gradient(
        lambda x: float((linear_forward(x, w_np, b_np)[0] * upstream).sum()),
        x_np,
    )
    num_dw = numerical_gradient(
        lambda w: float((linear_forward(x_np, w, b_np)[0] * upstream).sum()),
        w_np,
    )
    assert_grad_close(grads.dx, num_dx, name="linear_dx_fd")
    assert_grad_close(grads.dweight, num_dw, name="linear_dw_fd")

    if use_bias:
        assert grads.dbias is not None and b_t is not None and b_t.grad is not None
        assert_grad_close(grads.dbias, b_t.grad.numpy(), name="linear_db_torch")
        assert b_np is not None
        num_db = numerical_gradient(
            lambda b: float((linear_forward(x_np, w_np, b)[0] * upstream).sum()),
            b_np,
        )
        assert_grad_close(grads.dbias, num_db, name="linear_db_fd")
    else:
        assert grads.dbias is None


def test_tiny_mlp_training_step_reduces_loss() -> None:
    rng = np.random.default_rng(7)
    x = Tensor(rng.normal(size=(8, 4)), requires_grad=False)
    y_target = Tensor(rng.normal(size=(8, 2)), requires_grad=False)

    w1 = Tensor(rng.normal(scale=0.3, size=(4, 8)), requires_grad=True)
    b1 = Tensor(np.zeros((1, 8)), requires_grad=True)
    w2 = Tensor(rng.normal(scale=0.3, size=(8, 2)), requires_grad=True)
    b2 = Tensor(np.zeros((1, 2)), requires_grad=True)
    params = [w1, b1, w2, b2]

    losses: list[float] = []
    lr = 0.1
    for _ in range(50):
        for p in params:
            p.zero_grad()
        pred = (x @ w1 + b1).relu() @ w2 + b2
        diff = pred - y_target
        loss = (diff * diff).mean()
        losses.append(float(loss.data))
        loss.backward()
        for p in params:
            assert p.grad is not None
            p.data = p.data - lr * p.grad

    assert losses[-1] < losses[0] * 0.5

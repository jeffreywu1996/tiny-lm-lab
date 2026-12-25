"""Week 1-2 analytical backward-pass verification suite.

Each test is initially marked `xfail(raises=NotImplementedError, strict=True)` so
bootstrap CI stays green while stubs raise NotImplementedError. As soon as you
implement an op, pytest will fail with XPASS until you remove its `xfail` marker
and prove full parity against both float64 finite differences and torch.autograd.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tiny_lm_lab.microtensor import (
    assert_grad_close,
    log_softmax_cross_entropy_backward,
    log_softmax_cross_entropy_forward,
    numerical_gradient,
    rmsnorm_backward,
    rmsnorm_forward,
    scaled_dot_product_attention_backward,
    scaled_dot_product_attention_forward,
    swiglu_backward,
    swiglu_forward,
)


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Week 1 Lab 1: RMSNorm")
@pytest.mark.parametrize("scale", [1.0, 1e-4])
def test_lab1_rmsnorm_gradcheck(scale: float) -> None:
    rng = np.random.default_rng(101)
    x_np = rng.normal(scale=scale, size=(2, 3, 5))
    w_np = rng.normal(size=(5,))
    upstream = rng.normal(size=(2, 3, 5))
    eps = 1e-6

    out, cache = rmsnorm_forward(x_np, w_np, eps=eps)
    grads = rmsnorm_backward(upstream, cache)

    # PyTorch reference
    x_t = torch.tensor(x_np, requires_grad=True)
    w_t = torch.tensor(w_np, requires_grad=True)
    rms_t = torch.sqrt(torch.mean(x_t * x_t, dim=-1, keepdim=True) + eps)
    out_t = (x_t / rms_t) * w_t
    assert_grad_close(out, out_t.detach().numpy(), name="rmsnorm_forward")

    (out_t * torch.tensor(upstream)).sum().backward()
    assert x_t.grad is not None and w_t.grad is not None
    assert_grad_close(grads.dx, x_t.grad.numpy(), name="rmsnorm_dx_torch")
    assert_grad_close(grads.dweight, w_t.grad.numpy(), name="rmsnorm_dw_torch")

    # Finite-difference reference
    num_dx = numerical_gradient(
        lambda x: float((rmsnorm_forward(x, w_np, eps=eps)[0] * upstream).sum()),
        x_np,
    )
    num_dw = numerical_gradient(
        lambda w: float((rmsnorm_forward(x_np, w, eps=eps)[0] * upstream).sum()),
        w_np,
    )
    assert_grad_close(grads.dx, num_dx, name="rmsnorm_dx_fd")
    assert_grad_close(grads.dweight, num_dw, name="rmsnorm_dw_fd")


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Week 1 Lab 2: CrossEntropy")
@pytest.mark.parametrize("logit_shift", [0.0, 1000.0, -1000.0])
def test_lab2_cross_entropy_gradcheck(logit_shift: float) -> None:
    rng = np.random.default_rng(202)
    n_samples, vocab = 5, 7
    logits_np = rng.normal(size=(n_samples, vocab)) + logit_shift
    targets_np = rng.integers(0, vocab, size=(n_samples,), dtype=np.int64)
    grad_output = 1.7

    loss, cache = log_softmax_cross_entropy_forward(logits_np, targets_np)
    dlogits = log_softmax_cross_entropy_backward(grad_output, cache)

    # PyTorch reference
    logits_t = torch.tensor(logits_np, requires_grad=True)
    targets_t = torch.tensor(targets_np, dtype=torch.long)
    loss_t = F.cross_entropy(logits_t, targets_t, reduction="mean")
    assert np.isclose(loss, float(loss_t.item()), atol=1e-6, rtol=1e-5)

    (loss_t * grad_output).backward()
    assert logits_t.grad is not None
    assert_grad_close(dlogits, logits_t.grad.numpy(), name="ce_dlogits_torch")

    # Finite-difference reference
    num_dlogits = numerical_gradient(
        lambda z: grad_output * log_softmax_cross_entropy_forward(z, targets_np)[0],
        logits_np,
    )
    assert_grad_close(dlogits, num_dlogits, name="ce_dlogits_fd")


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Week 2 Lab 3: SwiGLU")
def test_lab3_swiglu_gradcheck() -> None:
    rng = np.random.default_rng(303)
    d_in, d_hidden = 4, 6
    x_np = rng.normal(size=(2, 3, d_in))
    w_gate_np = rng.normal(scale=0.5, size=(d_hidden, d_in))
    w_up_np = rng.normal(scale=0.5, size=(d_hidden, d_in))
    w_down_np = rng.normal(scale=0.5, size=(d_in, d_hidden))
    upstream = rng.normal(size=(2, 3, d_in))

    out, cache = swiglu_forward(x_np, w_gate_np, w_up_np, w_down_np)
    grads = swiglu_backward(upstream, cache)

    # PyTorch reference
    x_t = torch.tensor(x_np, requires_grad=True)
    wg_t = torch.tensor(w_gate_np, requires_grad=True)
    wu_t = torch.tensor(w_up_np, requires_grad=True)
    wd_t = torch.tensor(w_down_np, requires_grad=True)
    out_t = F.linear(F.silu(F.linear(x_t, wg_t)) * F.linear(x_t, wu_t), wd_t)
    assert_grad_close(out, out_t.detach().numpy(), name="swiglu_forward")

    (out_t * torch.tensor(upstream)).sum().backward()
    assert x_t.grad is not None and wg_t.grad is not None
    assert wu_t.grad is not None and wd_t.grad is not None
    assert_grad_close(grads.dx, x_t.grad.numpy(), name="swiglu_dx_torch")
    assert_grad_close(grads.dw_gate, wg_t.grad.numpy(), name="swiglu_dw_gate_torch")
    assert_grad_close(grads.dw_up, wu_t.grad.numpy(), name="swiglu_dw_up_torch")
    assert_grad_close(grads.dw_down, wd_t.grad.numpy(), name="swiglu_dw_down_torch")

    # Finite-difference reference
    num_dx = numerical_gradient(
        lambda x: float((swiglu_forward(x, w_gate_np, w_up_np, w_down_np)[0] * upstream).sum()),
        x_np,
    )
    num_dwg = numerical_gradient(
        lambda wg: float((swiglu_forward(x_np, wg, w_up_np, w_down_np)[0] * upstream).sum()),
        w_gate_np,
    )
    num_dwu = numerical_gradient(
        lambda wu: float((swiglu_forward(x_np, w_gate_np, wu, w_down_np)[0] * upstream).sum()),
        w_up_np,
    )
    num_dwd = numerical_gradient(
        lambda wd: float((swiglu_forward(x_np, w_gate_np, w_up_np, wd)[0] * upstream).sum()),
        w_down_np,
    )
    assert_grad_close(grads.dx, num_dx, name="swiglu_dx_fd")
    assert_grad_close(grads.dw_gate, num_dwg, name="swiglu_dw_gate_fd")
    assert_grad_close(grads.dw_up, num_dwu, name="swiglu_dw_up_fd")
    assert_grad_close(grads.dw_down, num_dwd, name="swiglu_dw_down_fd")


@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Week 2 Lab 4: Causal SDPA")
def test_lab4_causal_sdpa_gradcheck_and_no_future_leakage() -> None:
    rng = np.random.default_rng(404)
    shape = (2, 2, 4, 3)  # (B, H, T, d_k)
    q_np = rng.normal(scale=0.5, size=shape)
    k_np = rng.normal(scale=0.5, size=shape)
    v_np = rng.normal(scale=0.5, size=shape)
    upstream = rng.normal(size=shape)

    out, cache = scaled_dot_product_attention_forward(q_np, k_np, v_np, is_causal=True)
    grads = scaled_dot_product_attention_backward(upstream, cache)

    # PyTorch reference
    q_t = torch.tensor(q_np, requires_grad=True)
    k_t = torch.tensor(k_np, requires_grad=True)
    v_t = torch.tensor(v_np, requires_grad=True)
    out_t = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
    assert_grad_close(out, out_t.detach().numpy(), name="sdpa_forward")

    (out_t * torch.tensor(upstream)).sum().backward()
    assert q_t.grad is not None and k_t.grad is not None and v_t.grad is not None
    assert_grad_close(grads.dq, q_t.grad.numpy(), name="sdpa_dq_torch")
    assert_grad_close(grads.dk, k_t.grad.numpy(), name="sdpa_dk_torch")
    assert_grad_close(grads.dv, v_t.grad.numpy(), name="sdpa_dv_torch")

    # Finite-difference reference
    num_dq = numerical_gradient(
        lambda q: float(
            (
                scaled_dot_product_attention_forward(q, k_np, v_np, is_causal=True)[0] * upstream
            ).sum()
        ),
        q_np,
    )
    num_dk = numerical_gradient(
        lambda k: float(
            (
                scaled_dot_product_attention_forward(q_np, k, v_np, is_causal=True)[0] * upstream
            ).sum()
        ),
        k_np,
    )
    num_dv = numerical_gradient(
        lambda v: float(
            (
                scaled_dot_product_attention_forward(q_np, k_np, v, is_causal=True)[0] * upstream
            ).sum()
        ),
        v_np,
    )
    assert_grad_close(grads.dq, num_dq, name="sdpa_dq_fd")
    assert_grad_close(grads.dk, num_dk, name="sdpa_dk_fd")
    assert_grad_close(grads.dv, num_dv, name="sdpa_dv_fd")

    # Explicit causal invariance: modifying the last token's K/V must not affect earlier outputs.
    k_perturbed = k_np.copy()
    v_perturbed = v_np.copy()
    k_perturbed[:, :, -1, :] += 10.0
    v_perturbed[:, :, -1, :] += 10.0
    out_perturbed, _ = scaled_dot_product_attention_forward(
        q_np, k_perturbed, v_perturbed, is_causal=True
    )
    assert_grad_close(out[:, :, :-1, :], out_perturbed[:, :, :-1, :], name="sdpa_causal_invariance")

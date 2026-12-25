# Design Doc: tiny-lm-lab

- **Status:** approved
- **Date:** 2026-12-25

## Goal & Non-goals

**Goal:** Build a clean, deterministic, first-principles implementation of reverse-mode autodiff and modern decoder-only LLM pretraining, verified with exact gradient checks, iso-FLOP scaling curves, and measured 2-GPU DDP vs FSDP2 memory accounting.

**Observable "Done" Criteria:**
1. All 5 analytical backward passes (`linear`, `rmsnorm`, `log_softmax_cross_entropy`, `swiglu`, `causal_sdpa`) pass both `float64` central finite-difference gradcheck and `torch.autograd` parity (`atol=1e-6`, `rtol=1e-5`).
2. Modern decoder (`minilm/`: BPE, RoPE, GQA, RMSNorm, SwiGLU, `bf16` mixed precision, AdamW cosine warmup, gradient accumulation, activation checkpointing) trains reproducibly from a fixed seed and achieves >35% MFU on an A100.
3. Iso-FLOP scaling sweep across 3 model sizes (~15M, ~35M, ~80M params) produces reproducible validation loss curves at fixed compute budget.
4. 2-GPU DDP vs FSDP2 run validates measured peak VRAM against the analytical memory equation (weights + grads + optimizer states + activations) within 10%.

**Non-goals:**
- Writing raw CUDA C++ kernels (covered via Triton in a later repo).
- Multi-node 3D parallelism (TP/PP/CP).
- SFT / DPO / GRPO post-training or production serving (separate downstream repos).

## Architecture & Module Layout

```text
src/tiny_lm_lab/
├── microtensor/          # Weeks 1-2: NumPy-backed reverse-mode autograd & analytical ops
│   ├── tensor.py         # Tensor node, topological sort, reverse-mode backward(), unbroadcast
│   ├── ops.py            # Forward/backward kernels (linear reference + 4 Week 1-2 labs)
│   └── gradcheck.py      # Central finite-diff & PyTorch autograd equivalence checker
└── minilm/               # Weeks 3-6 (planned): PyTorch modern decoder, trainer, FSDP2 runner
```

## Verification & Test Plan

- **Unit tests (`pytest`):**
  - `tests/test_autograd_core.py`: DAG topological ordering, diamond gradient accumulation, broadcasting reduction, batched `matmul`, `linear` backward parity, deterministic 2-layer MLP loss reduction.
  - `tests/test_week1_labs.py`: Parametrized gradcheck suite for `rmsnorm`, `log_softmax_cross_entropy`, `swiglu`, and `causal_sdpa` (initially `xfail(raises=NotImplementedError, strict=True)` so CI stays green during bootstrap and enforces removal upon implementation).
- **CI Gates:** `ruff check`, `ruff format --check`, `pytest -v`, and `gitleaks` on every PR and `main` push.
- **Compute Budget Guardrail:** Smoke-test all training scripts locally on CPU/MPS (<4 GB RAM) and via short 10-step cloud L4 runs before launching A100 scaling or 2-GPU FSDP2 runs (~$15–25 total repo cloud budget).

## Security & Failure Modes

- Public repository: zero credentials, no private datasets, checksum-verified CI tooling, automated `gitleaks` scanning.
- Numerical stability failure modes explicitly guarded in tests: softmax overflow (large logits $\pm 1000$), RMSNorm zero/near-zero inputs (`eps`), causal mask future-token gradient leakage (verify $\partial L / \partial Q_i$ never depends on $K_j, V_j$ for $j > i$).

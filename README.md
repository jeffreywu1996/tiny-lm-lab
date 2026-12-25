# tiny-lm-lab

From-scratch reverse-mode autograd, modern mini-LLM pretraining, iso-FLOP scaling ablations, and 2-GPU DDP vs FSDP2 memory verification in Python and PyTorch.

Part 1 of a 4-repo vertical LLM engineering series:
1. **`tiny-lm-lab`** *(this repo)* — Backprop math, modern decoder pretraining, scaling, distributed memory accounting.
2. `tool-posttrain` *(planned)* — SFT, deterministic tool-calling evals, DPO, and GRPO (RLVR).
3. `mini-infer` *(planned)* — PagedAttention, prefix caching, continuous batching, CUDA Graphs, constrained decoding.
4. `triton-llm-kernels` *(planned)* — Custom Triton fused ops, FlashAttention-lite, W4A16/FP8 quantization & profiling.

## Roadmap & Status

| Phase | Module | Scope | Status |
|---|---|---|---|
| **1. Autograd & Math** | `microtensor/` | Reverse-mode DAG engine, central finite-diff + PyTorch `gradcheck`, worked `linear`, Week 1–2 hand-derived ops (`rmsnorm`, `cross_entropy`, `swiglu`, `causal_sdpa`) | In progress (starter + tests ready) |
| **2. Modern Decoder** | `minilm/` | BPE tokenization, RoPE, GQA, RMSNorm, SwiGLU, `bf16` mixed precision, AdamW cosine warmup, gradient accumulation, activation checkpointing | Planned (Weeks 3–4) |
| **3. Iso-FLOP Scaling** | `experiments/scaling/` | Fixed-FLOP comparison across 15M / 35M / 80M parameter models with MFU tracking | Planned (Week 5) |
| **4. Distributed Lab** | `experiments/distributed/` | 2-GPU DDP vs FSDP2 peak VRAM accounting vs analytical memory model | Planned (Week 6) |

## Quickstart

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Week 1–2 Lab Workflow (`microtensor/`)

1. Read [docs/week1-math-guide.md](docs/week1-math-guide.md) for exact shapes, forward equations, and derivation checklists.
2. Inspect the worked reference op (`linear_forward` / `linear_backward`) in `src/tiny_lm_lab/microtensor/ops.py`.
3. Implement one op per feature branch (`rmsnorm`, `log_softmax_cross_entropy`, `swiglu`, `scaled_dot_product_attention`).
4. Remove the `@pytest.mark.xfail(...)` decorator for that op in `tests/test_week1_labs.py` and verify exact parity against both `float64` central finite differences and `torch.autograd`:

```bash
uv run pytest tests/test_week1_labs.py -v
```

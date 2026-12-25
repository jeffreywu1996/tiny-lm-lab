# tiny-lm-lab

From-scratch reverse-mode autograd, modern mini-LLM pretraining (RoPE, GQA, RMSNorm, SwiGLU, `bf16`), iso-FLOP scaling experiments, and 2-GPU DDP vs FSDP2 memory accounting.

## Status
- **Active phase:** Week 1–2 (`microtensor/`).
- **Working:** Core reverse-mode `Tensor` DAG engine, broadcasting gradient reduction, `linear` analytical backward, and deterministic `gradcheck` harness (finite-diff `float64` + `torch.autograd` parity).
- **Next:** Implement the 4 Week 1–2 hand-derived ops in `src/tiny_lm_lab/microtensor/ops.py` (`rmsnorm`, `log_softmax_cross_entropy`, `swiglu`, `scaled_dot_product_attention`) and flip their `xfail(strict=True)` tests in `tests/test_week1_labs.py` to passing.

## Layout
- `src/tiny_lm_lab/microtensor/` — Minimal reverse-mode autograd engine (`tensor.py`), analytical ops (`ops.py`), and finite-diff / PyTorch verification (`gradcheck.py`).
- `tests/` — Deterministic `pytest` suite (`test_autograd_core.py`, `test_week1_labs.py`).
- `docs/design/20261225-tiny-lm-lab.md` — Repo design doc, verification contracts, and milestones.
- `docs/week1-math-guide.md` — Forward equations and derivation checklist for Week 1–2 ops.
- `.agents/PROJECT_STATE.md` — Compact live milestone tracker.

## Engineering Rules
- **Public repo:** Never commit secrets, credentials, local machine paths, or private notes.
- **Branch → PR → green CI → merge:** Never push directly to `main`.
- **Verification before commit:** Run `uv run ruff check . && uv run ruff format --check . && uv run pytest -v`.
- **Numerical discipline:** Run `gradcheck` in `float64` (`eps=1e-6`, `atol=1e-6`, `rtol=1e-5`) and verify against `torch.autograd` for every new analytical backward pass.
- **No AI attribution trailers** in commits or PR bodies.

## Detailed Refs
- `docs/design/20261225-tiny-lm-lab.md`: Architecture, non-goals, compute budget, and verification plan.
- `docs/week1-math-guide.md`: Equations and shapes for the Week 1–2 backward-pass exercises.

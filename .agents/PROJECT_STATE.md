# Project State: tiny-lm-lab

- **Updated:** 2026-12-25
- **Phase:** Week 1–2 (`microtensor/` hand-derived backprop labs)
- **Completed:**
  - Repo bootstrap (`uv`, `ruff`, `pytest`, public GitHub Actions CI + `gitleaks`, `main` branch protection)
  - Core reverse-mode `Tensor` engine (`add`, `sub`, `mul`, `matmul`, `sum`, `mean`, `pow`, `exp`, `log`, `reshape`, `transpose`, broadcast unreduction)
  - `gradcheck` harness (central finite differences in `float64` + PyTorch `autograd` parity)
  - Worked reference op: `linear_forward` / `linear_backward`
- **In Progress / Next Up:**
  1. Implement `rmsnorm_forward` / `rmsnorm_backward`
  2. Implement `log_softmax_cross_entropy_forward` / `log_softmax_cross_entropy_backward`
  3. Implement `swiglu_forward` / `swiglu_backward`
  4. Implement `scaled_dot_product_attention_forward` / `scaled_dot_product_attention_backward`
- **Upcoming Phases:**
  - Weeks 3–4: `minilm/` modern decoder (BPE, RoPE, GQA, RMSNorm, SwiGLU, `bf16`, AdamW, activation checkpointing)
  - Week 5: Iso-FLOP scaling sweep (15M / 35M / 80M) + MFU logging
  - Week 6: 2-GPU DDP vs FSDP2 analytical vs measured VRAM verification

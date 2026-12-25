# Week 1–2 Math & Backprop Lab Guide

Goal: derive and implement the forward and backward passes for the four core building blocks of a modern Transformer, verifying each against **both** `float64` central finite differences and `torch.autograd`.

Start by reading the worked reference (`linear_forward` / `linear_backward`) in `src/tiny_lm_lab/microtensor/ops.py`.

---

## Lab 1: RMSNorm (`rmsnorm_forward` / `rmsnorm_backward`)

Given input $x \in \mathbb{R}^{\dots \times d}$ and learnable scale $g \in \mathbb{R}^{d}$:

$$\text{rms}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad \hat{x} = \frac{x}{\text{rms}(x)}, \qquad y = \hat{x} \odot g$$

**Derivation checklist:**
1. Let $r = 1 / \text{rms}(x)$ so $\hat{x} = x \cdot r$.
2. Compute $dg$ by summing $dy \odot \hat{x}$ over all batch/sequence axes (every axis except the last).
3. For $dx$, remember $x$ influences $y$ along **two** paths: directly through $x \cdot r$, and indirectly through $r(x)$. Apply the product rule and collect the inner dot product $\langle dy \odot g, \hat{x} \rangle$ along the last axis.
4. **Watch out:** Keep `keepdims=True` on last-axis reductions so broadcasting stays explicit.

---

## Lab 2: Fused Log-Softmax Cross-Entropy (`log_softmax_cross_entropy_forward` / `_backward`)

Given logits $z \in \mathbb{R}^{N \times V}$ and integer class targets $t \in \{0, \dots, V-1\}^{N}$:

$$\text{lse}(z_n) = m_n + \log \sum_{v=1}^{V} \exp(z_{n,v} - m_n), \quad m_n = \max_v z_{n,v}$$

$$L = -\frac{1}{N} \sum_{n=1}^{N} \bigl(z_{n, t_n} - \text{lse}(z_n)\bigr)$$

**Derivation checklist:**
1. Subtract $m_n = \max_v z_{n,v}$ before `exp` — tests include logits at $\pm 1000$ to catch overflow/NaN.
2. Differentiate $L$ with respect to $z_{n,v}$: notice $\frac{\partial}{\partial z_{n,v}} \text{lse}(z_n) = \text{softmax}(z_n)_v = p_{n,v}$.
3. Combine the target indicator $\mathbb{1}[v = t_n]$ and scale by the upstream scalar `grad_output / N`.

---

## Lab 3: SwiGLU (`swiglu_forward` / `swiglu_backward`)

Modern LLMs (Llama, Qwen, Gemma) replace standard 2-layer ReLU MLPs with a gated SiLU block. Given $x \in \mathbb{R}^{\dots \times d_{\text{in}}}$ and weights $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{\text{hidden}} \times d_{\text{in}}}$, $W_{\text{down}} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{hidden}}}$:

$$a = x W_{\text{gate}}^\top, \quad b = x W_{\text{up}}^\top, \quad h = \text{SiLU}(a) \odot b, \quad y = h W_{\text{down}}^\top$$

where $\text{SiLU}(a) = a \cdot \sigma(a)$ and $\sigma(a) = \frac{1}{1 + e^{-a}}$.

**Derivation checklist:**
1. Derive $\text{SiLU}'(a) = \sigma(a) + a \cdot \sigma(a)(1 - \sigma(a)) = \sigma(a)\bigl(1 + a(1 - \sigma(a))\bigr)$.
2. Backpropagate through the final projection $W_{\text{down}}$, split across the Hadamard product $h = \text{SiLU}(a) \odot b$ to get $da$ and $db$, then sum the two input-gradient contributions into $dx = dx_{\text{gate}} + dx_{\text{up}}$.
3. Support arbitrary leading batch dimensions `(*batch, d_in)` by flattening leading axes to 2D for weight-gradient accumulation.

---

## Lab 4: Causal Scaled Dot-Product Attention (`scaled_dot_product_attention_forward` / `_backward`)

Given $Q, K, V \in \mathbb{R}^{B \times H \times T \times d_k}$ and scale $s = 1/\sqrt{d_k}$:

$$S = s \cdot Q K^\top + M_{\text{causal}}, \qquad P = \text{softmax}_{\text{last}}(S), \qquad O = P V$$

where $M_{\text{causal}}[i, j] = 0$ if $j \le i$ else $-\infty$.

**Derivation checklist:**
1. Forward: apply stable softmax along the key axis (`axis=-1`).
2. Backward through $O = P V$: $dV = P^\top dO$ and $dP = dO \, V^\top$.
3. Backward through row-wise softmax $P = \text{softmax}(S)$:
   $$dS_{i,j} = P_{i,j}\Bigl(dP_{i,j} - \sum_{k} P_{i,k}\, dP_{i,k}\Bigr)$$
   Notice that for masked positions $j > i$, $P_{i,j} = 0$, so $dS_{i,j} = 0$ automatically — zero future-token gradient leakage!
4. Backward through $S = s \cdot Q K^\top$: compute $dQ$ and $dK$ with proper last-two-axes transpose (`swapaxes(-1, -2)`).

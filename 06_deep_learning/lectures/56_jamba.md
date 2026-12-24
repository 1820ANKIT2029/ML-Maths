# 06.8d · Jamba

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/56_jamba.md) · [Full lecture](../lectures/56_jamba.md) · [Problem set](../notebooks/56_jamba.ipynb)

**Syllabus coverage.** Jamba

## 1. Why mix state-space layers and attention in one network?

A long transcript contains repeated background information and occasional facts that must be retrieved exactly. A running summary and a searchable history offer different trade-offs.

Jamba interleaves Mamba and attention layers with dense or mixture-of-experts feedforward blocks. The layer schedule determines the memory cost.

![token stream → state-space blocks → attention blocks → routed features](../diagrams/56_jamba.svg)

## 2. Mathematical formulation

Follow the prescribed sequence of attention and state-space layers. Within a routed layer select experts separately for each token and combine their outputs.

| Symbol | Meaning and shape |
|---|---|
| $X$ | T token rows |
| $F_l$ | layer mixer |
| $N$ | normalization |
| $E_j$ | expert networks |
| $p_{ij}$ | router weight |
| $H,Y$ | intermediate and final token features |
| $M(T)$ | stored state and cache scalar count |

$$
H=X+F_l(N(X)),\qquad Y_i=H_i+\sum_{j\in S_i}p_{ij}E_j(N(H_i))\tag{1}
$$

The displayed pre-normalized block is schematic. The mixer follows a fixed schedule. The set $S_i$ contains the selected experts for token $i$ in a routed layer. This routing decision is different from choosing the layer type.

$$
M(T)\approx 2L_aThd_h+L_s dN_s\tag{2}
$$

The estimate counts cached scalars for $L_a$ attention layers with $h$ key-value heads of width $d_h$ and $L_s$ state layers of width $d$ with $N_s$ modes. It omits weights, local convolution buffers and temporary workspaces.

**Key assumptions.** The memory count assumes a full cache in attention layers and fixed-size recurrent states. A sliding cache changes long-context growth.

## 3. A worked example

Find entry $(1,1)$ of **Mixed features** by pairing the first row of **Route weights** with the first column of **Expert outputs**. Predict the output shape first.

![Route weights times Expert outputs gives Mixed features.](../diagrams/matrix/56_jamba.svg)

$$
\begin{bmatrix}3/4&1/4\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&4\end{bmatrix}=\begin{bmatrix}3/2&1\\0&4\end{bmatrix}\tag{3}
$$

The first entry is $(3/4)(2) + (1/4)(0)=3/2$. For fixed example expert vectors the first token gets $(1.5,1)$ and the second $(0,4)$. Real experts compute token-dependent outputs.

## 4. Does one attention layer change the long-context memory order?

Yes. The state cache is constant in context length, but any full-history attention layer stores keys and values proportional to length. A hybrid can reduce the slope without eliminating length dependence.

### At what length does the attention cache dominate?

Use two attention layers with four key/value heads of width 64 and six state layers with width 512 and 16 modes. Compare scalar counts at length $T$.

$$
2(2)T(4)(64)=6(512)(16)\iff T=48.\tag{4}
$$

Above 48 tokens this simplified attention cache is larger. Buffer sizes and numerical precision must be included before estimating device memory.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Attention frequency | explicit retrieval capacity | limited direct recall | large cache |

**Strength.** Combines multiple memory mechanisms.

**Limitation.** Sparse expert activation does not eliminate storage of expert weights.

**Time and space.** Full attention contributes quadratic prefill work per attention layer. The simplified state scan is linear in sequence length.

## 6. Experiment

Build a miniature causal hybrid with a selective scalar scan and periodic attention. Check prefix invariance and compare cache budgets.

<details>
<summary>Interpret the result</summary>

This exercise studies the schedule and storage terms. It does not reconstruct a pretrained Jamba model.

</details>

## 7. Problem set

1. Does one attention layer change the long-context memory order?
2. Find entry $(1,1)$ of **Mixed features** by pairing the first row of **Route weights** with the first column of **Expert outputs**. Predict the output shape first.
3. Build a miniature causal hybrid with a selective scalar scan and periodic attention. Check prefix invariance and compare cache budgets.

[Work through the calculations](../notebooks/56_jamba.ipynb) · [Mamba](../notes/55_mamba.md) · [Transformer Building Blocks](../notes/35_transformer_blocks.md)

Further reading · [Research paper · arXiv 2403.19887](https://arxiv.org/abs/2403.19887)

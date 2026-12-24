# 06.8d · Jamba

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/56_jamba.md) · [Full lecture](../lectures/56_jamba.md) · [Problem set](../notebooks/56_jamba.ipynb)

### 1. The Big Picture (What & Why)

**Why mix state-space layers and attention in one network?**

A long transcript contains repeated background information and occasional facts that must be retrieved exactly. A running summary and a searchable history offer different trade-offs.

Jamba interleaves Mamba and attention layers with dense or mixture-of-experts feedforward blocks. The layer schedule determines the memory cost.

### 2. How It Works (Intuition & Algorithm)

Follow the prescribed sequence of attention and state-space layers. Within a routed layer select experts separately for each token and combine their outputs.

~~~text
token stream
   |
   +--> state-space blocks
   |
   +--> attention blocks
   |
   +--> routed features
~~~

### 3. Visual / Diagram

![token stream → state-space blocks → attention blocks → routed features](../diagrams/56_jamba.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Mixed features** by pairing the first row of **Route weights** with the first column of **Expert outputs**. Predict the output shape first.

![Route weights times Expert outputs gives Mixed features.](../diagrams/matrix/56_jamba.svg)

$$
\begin{bmatrix}3/4&1/4\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&4\end{bmatrix}=\begin{bmatrix}3/2&1\\0&4\end{bmatrix}\tag{3}
$$

The first entry is $(3/4)(2) + (1/4)(0)=3/2$. For fixed example expert vectors the first token gets $(1.5,1)$ and the second $(0,4)$. Real experts compute token-dependent outputs.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Attention frequency | explicit retrieval capacity | limited direct recall | large cache |

**Strength.** Combines multiple memory mechanisms.

**Limitation.** Sparse expert activation does not eliminate storage of expert weights.

**Time and space.** Full attention contributes quadratic prefill work per attention layer. The simplified state scan is linear in sequence length.

### 6. Practical Checks & Companion Notebook

**Experiment.** Build a miniature causal hybrid with a selective scalar scan and periodic attention. Check prefix invariance and compare cache budgets.

**Sanity check.** This exercise studies the schedule and storage terms. It does not reconstruct a pretrained Jamba model.

[Open the problem set](../notebooks/56_jamba.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Does one attention layer change the long-context memory order?

<details>
<summary>Worked argument</summary>

Yes. The state cache is constant in context length, but any full-history attention layer stores keys and values proportional to length. A hybrid can reduce the slope without eliminating length dependence.

</details>

**Related topics.** [Mamba](../notes/55_mamba.md) · [Transformer Building Blocks](../notes/35_transformer_blocks.md)

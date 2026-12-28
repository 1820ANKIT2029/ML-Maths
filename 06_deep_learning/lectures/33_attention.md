# 06.4a · Attention Mechanisms

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/33_attention.md) · [Full lecture](../lectures/33_attention.md) · [Problem set](../notebooks/33_attention.ipynb)

**Syllabus coverage.** Attention Mechanisms (Scaled Dot-Product, Multi-Head, Self/Cross, Sparse, FlashAttention v1-v3, Linear/Performer/cosFormer, PagedAttention)

## 1. How can a token choose which other tokens matter?

A pronoun can refer to a noun several words away. A fixed local average treats unrelated words as equally useful.

Attention computes input-dependent weights by comparing queries with keys and uses the weights to combine values.

![queries and keys → scaled scores → mask and softmax → value mixture](../diagrams/33_attention.svg)

## 2. Mathematical formulation

Compute query–key scores. Block forbidden pairs before normalizing each query row, then mix the value rows using those probabilities.

| Symbol | Meaning and shape |
|---|---|
| $Q$ | n by d queries |
| $K$ | m by d keys |
| $V$ | m by v values |
| $M$ | n by m additive mask |
| $A$ | attention probabilities |
| $S,Y$ | n by m scores and n by v outputs |
| $c_i$ | largest allowed score for query i |

$$
S=QK^\top/\sqrt d+M,\qquad A=\operatorname{softmax}_{\rm row}(S),\quad Y=AV\tag{1}
$$

An allowed pair has mask zero. A forbidden pair receives negative infinity before normalization. Each query needs a valid key. Queries and keys from one sequence give self-attention. Using keys and values from another gives cross-attention.

$$
Y_i=\sum_j\frac{\exp(S_{ij}-c_i)}{\sum_l\exp(S_{il}-c_i)}V_j,\qquad c_i=\max_j S_{ij}\tag{2}
$$

Subtracting the maximum cancels in the fraction. For mutually independent, centered, unit-variance entries, $E[q_j k_j]=0$ and $E[q_j^2k_j^2]=1$. Covariances between different products vanish. Summing the $d$ variances gives $\operatorname{Var}(q^\top k)=d$, so division by $\sqrt d$ makes the variance one under these assumptions. Multi-head attention concatenates several such outputs and learns a mixing projection.

**Key assumptions.** Each query must have at least one valid key. The variance argument uses independent, centered, unit-variance query and key entries.

#### Which part of attention is expensive?

Multiple heads use independent projections. If $Y_h$ is head $h$ with value width $v$, then $[Y_1,\ldots,Y_H]W_O$ returns to width $d_{\rm model}$ using $W_O\in\mathbb R^{Hv\times d_{\rm model}}$. Sparse attention restricts the allowed query–key pairs, for example to a local window.

**[FlashAttention](https://arxiv.org/abs/2205.14135)** tiles exact attention and merges running normalizers. **[v2](https://arxiv.org/abs/2307.08691)** improves work partitioning and parallelism. **[v3](https://arxiv.org/abs/2407.08608)** overlaps data movement with computation and supports low-precision paths. **[PagedAttention](https://arxiv.org/abs/2309.06180)** manages blocks of cached keys and values across requests. These memory optimizations leave the mathematical dense attention pattern intact.

**Linear attention** replaces the exponential kernel by a factorization. For nonnegative feature matrices $F_Q,F_K$ of common width $r$, all keys visible and positive denominators,

$$
Y=\operatorname{diag}(F_Q(F_K^\top\mathbf1))^{-1}F_Q(F_K^\top V).\tag{3}
$$

The shared summary $F_K^\top V$ is only $r\times v$. Causal attention needs prefix summaries. [Performer](https://arxiv.org/abs/2009.14794) approximates the softmax kernel with random features. [cosFormer](https://arxiv.org/abs/2202.08791) uses a different kernel whose cosine reweighting separates via $\cos(a-b)=\cos a\cos b+\sin a\sin b$.

## 3. A worked example

Find entry $(1,1)$ of **Contexts** by pairing the first row of **Attention weights** with the first column of **Values**. Predict the output shape first.

![Attention weights times Values gives Contexts.](../diagrams/matrix/33_attention.svg)

$$
\begin{bmatrix}1&0\\1/4&3/4\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&4\end{bmatrix}=\begin{bmatrix}2&0\\1/2&3\end{bmatrix}\tag{4}
$$

The first entry is $(1)(2) + (0)(0)=2$. The first row can use only the first value. The second row combines the values into $(.5,3)$.

## 4. Why is averaging two independently normalized attention blocks incorrect?

Let their unnormalized masses be $z_1,z_2$ and local outputs $u_1,u_2$. The joint output is $(z_1u_1+z_2u_2)/(z_1+z_2)$. Equal averaging works generally only for equal masses. Exact tiled attention maintains the running maximum and mass. If a block uses local maximum $c_b$, its stored mass is $\sum_{j\in b}e^{s_j-c_b}$. For common maximum $c$, multiply each stored mass and weighted numerator by $e^{c_b-c}$ before adding, since $e^{s_j-c_b}e^{c_b-c}=e^{s_j-c}$. Skip blocks without a visible key.

### Where do attention score gradients vanish?

For a single query with weights $a_j$, scalar values $v_j$ and output $y=\sum_j a_jv_j$, differentiate with respect to logit $s_k$.

$$
\frac{\partial y}{\partial s_k}=\sum_j v_j a_j(\mathbf1[j=k]-a_k)=a_k(v_k-y).\tag{5}
$$

If all values agree, reweighting cannot change the output. This is a useful test even with unequal scores.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Head width | per-head similarity dimension | restricted comparisons | costly projections |

**Strength.** Connects distant positions directly.

**Limitation.** Unrestricted score formation grows quadratically in length.

**Time and space.** Dense work is $O(nm(d+v))$ and explicit scores occupy $O(nm)$ space.

## 6. Experiment

Implement online softmax accumulation over key blocks. Verify agreement with a full attention row at several tile sizes.

<details>
<summary>Interpret the result</summary>

Rescale both accumulated mass and numerator when a larger maximum appears. The small demonstration checks algebra only.

</details>

## 7. Problem set

1. Why is averaging two independently normalized attention blocks incorrect?
2. Find entry $(1,1)$ of **Contexts** by pairing the first row of **Attention weights** with the first column of **Values**. Predict the output shape first.
3. Implement online softmax accumulation over key blocks. Verify agreement with a full attention row at several tile sizes.

[Work through the calculations](../notebooks/33_attention.ipynb) · [Positional Encoding](../notes/34_position.md) · [Transformer Building Blocks](../notes/35_transformer_blocks.md)

Further reading · [Research paper · arXiv 1706.03762](https://arxiv.org/abs/1706.03762)

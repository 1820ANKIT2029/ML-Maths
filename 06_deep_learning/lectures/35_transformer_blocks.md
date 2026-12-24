# 06.4c · Transformer Building Blocks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/35_transformer_blocks.md) · [Full lecture](../lectures/35_transformer_blocks.md) · [Problem set](../notebooks/35_transformer_blocks.ipynb)

**Syllabus coverage.** Building Blocks (LayerNorm, RMSNorm, FFN, Activations, Residuals, KV Cache, MoE Routing)

## 1. What does a transformer block do besides attention?

A token first needs information from its neighbors. It then needs a nonlinear computation on its own updated features.

A standard block alternates token mixing and positionwise feature transformations, with normalization and residual paths.

![normalize → attention and skip → normalize again → feedforward and skip](../diagrams/35_transformer_blocks.svg)

## 2. Mathematical formulation

Start from a residual stream. One branch mixes information between tokens, the next mixes channels within each token. Each writes its correction back to the stream.

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d tokens |
| $N$ | row normalization |
| $W_1,W_2$ | d by h and h by d matrices |
| $f$ | activation |
| $Y$ | block output |
| $H$ | intermediate residual stream |
| $\operatorname{Attn}$ | attention sublayer |

$$
H=X+\operatorname{Attn}(N(X)),\qquad Y=H+f(N(H)W_1)W_2\tag{1}
$$

In this pre-normalized block the residual width stays fixed. LayerNorm centers features and divides by standard deviation. RMSNorm skips centering and divides by root mean square with a stabilizer. A gated FFN multiplies a nonlinear branch by another projection.

$$
\operatorname{SwiGLU}(X)=[\operatorname{Swish}(XW_g)\odot XW_v]W_o\tag{2}
$$

The gate and value projections share output width. A mixture of experts instead routes each token to a subset of FFNs and sums selected outputs with router weights. Cached keys and values reuse previous attention projections during causal decoding.

**Key assumptions.** Reusing cached keys and values assumes the prefix representations remain fixed when new tokens arrive. This holds for causal decoding with consistent positions.

#### What is evaluated for one token?

Let $x$ be a width-$d$ row, $g$ the learned gains and $\epsilon>0$ a stabilizer. RMSNorm returns $g\odot x/\sqrt{xx^\top/d+\epsilon}$. For the gated FFN above, $W_g,W_v$ map width $d$ to $h$ and $W_o$ maps $h$ back to $d$.

A router matrix $R$ supplies one logit per expert. Let $S$ collect the $k$ highest logits in $xR$ and $E_j$ be expert $j$. A normalized top-$k$ mixture computes

$$
y=\sum_{j\in S}\frac{\exp((xR)_j)}{\sum_{l\in S}\exp((xR)_l)}E_j(x).\tag{3}
$$

With one chosen expert this weight is exactly one, so this particular normalization gives no local task gradient to the router through its weight. Router training and load balancing require care.

## 3. A worked example

Find entry $(1,1)$ of **Hidden scores** by pairing the first row of **Tokens** with the first column of **Projection**. Predict the output shape first.

![Tokens times Projection gives Hidden scores.](../diagrams/matrix/35_transformer_blocks.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&-2&1\\0&1&-1\end{bmatrix}=\begin{bmatrix}1&-2&1\\0&1&-1\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1) + (0)(0)=1$. ReLU makes the first hidden row $(1,0,1)$ and the second $(0,1,0)$. A second projection restores width two before the skip addition.

## 4. Why does a KV cache still grow even though only one token is decoded at a time?

Every generated position adds both a key and value. With $L$ layers, $T$ tokens, $h$ key-value heads of width $d_h$ and $b$ bytes per number, cache storage per sequence is $2LThd_h b$ bytes.

### How much memory does decoding require?

For one sequence with 32 layers, 4096 positions, eight key/value heads of width 128 and two bytes per scalar, include both cached arrays.

$$
2\cdot32\cdot4096\cdot8\cdot128\cdot2=536870912\ \mathrm{bytes}.\tag{5}
$$

That is 512 MiB before allocation overhead. Doubling the number of cached positions doubles this quantity even with a fixed number of experts.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| FFN expansion | hidden feature count | narrow transformation | large weight matrices |

**Strength.** Different sublayers specialize in token and feature mixing.

**Limitation.** Unused expert capacity still occupies parameter memory.

**Time and space.** A dense FFN costs $O(ndh)$ work and $O(dh)$ parameters in addition to attention.

## 6. Experiment

Estimate cache storage across context lengths with full and grouped key-value heads. Verify the residual width of a small FFN.

<details>
<summary>Interpret the result</summary>

Reducing KV heads reduces cache storage in direct proportion. The query head count can remain fixed.

</details>

## 7. Problem set

1. Why does a KV cache still grow even though only one token is decoded at a time?
2. Find entry $(1,1)$ of **Hidden scores** by pairing the first row of **Tokens** with the first column of **Projection**. Predict the output shape first.
3. Estimate cache storage across context lengths with full and grouped key-value heads. Verify the residual width of a small FFN.

[Work through the calculations](../notebooks/35_transformer_blocks.ipynb) · [Attention Mechanisms](../notes/33_attention.md) · [Decoder-Only Transformers](../notes/37_decoders.md)

Further reading · [Research paper · arXiv 1701.06538](https://arxiv.org/abs/1701.06538)

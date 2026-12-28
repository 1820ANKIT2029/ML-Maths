# 06.4b · Positional Encoding

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/34_position.md) · [Full lecture](../lectures/34_position.md) · [Problem set](../notebooks/34_position.ipynb)

**Syllabus coverage.** Positional Encoding (Sinusoidal, RoPE, ALiBi)

## 1. How can attention distinguish a word's position from its identity?

Reversing who chased whom preserves the word inventory. The interpretation changes because order matters.

Position mechanisms encode order through additive vectors, rotations of query and key pairs, or distance-dependent score biases.

![token position → frequency or slope → modify scores → relative preference](../diagrams/34_position.svg)

## 2. Mathematical formulation

Decide whether positions enter token embeddings, rotate projected feature pairs or bias the final scores. Compare two tokens before and after shifting both positions.

| Symbol | Meaning and shape |
|---|---|
| $t,j$ | position indices |
| $\omega$ | angular frequency |
| $R_t$ | two-dimensional rotation |
| $Q,K$ | query and key rows |
| $m$ | positive bias slope |
| $q,k$ | two-coordinate query and key columns |

$$
R_t=\begin{bmatrix}\cos(t\omega)&-\sin(t\omega)\\\sin(t\omega)&\cos(t\omega)\end{bmatrix}\tag{1}
$$

Sinusoidal encoding adds sine and cosine pairs to token embeddings using different frequencies. Rotary position embeddings rotate query and key components in pairs after projection.

$$
(R_t q)^\top(R_j k)=q^\top R_{j-t} k\tag{2}
$$

Transpose reverses the first rotation. Composing rotations adds their angles. ALiBi instead subtracts $m(t-j)$ from a causal score for $j\le t$, with slopes varying across heads. Future keys remain masked.

**Key assumptions.** Rotation acts on pairs of channels. The simple relative identity requires the same frequency for the corresponding query and key pair.

#### Three places to insert position

For even width $d$, let $\omega_j=10000^{-2j/d}$ with $0\le j<d/2$. Sinusoidal encoding adds the following row to each input embedding at position $t$.

$$
P_{t,2j}=\sin(t\omega_j),\qquad P_{t,2j+1}=\cos(t\omega_j).\tag{3}
$$

Its inner product with row $s$ sums $\cos((t-s)\omega_j)$ over pairs. Expanding the dot product of two sums also creates content–position terms. RoPE rotates projected content pairs directly. ALiBi changes the attention logits after their dot products.

## 3. A worked example

Find entry $(1,1)$ of **Rotated query** by pairing the first row of **Quarter turn** with the first column of **Query**. Predict the output shape first.

![Quarter turn times Query gives Rotated query.](../diagrams/matrix/34_position.svg)

$$
\begin{bmatrix}0&-1\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}-1\\2\end{bmatrix}\tag{4}
$$

The first entry is $(0)(2) + (-1)(1)=-1$. The result is $(-1,2)$ with unchanged squared norm 5. Rotating the key by the same angle preserves the dot product.

## 4. Does relative position guarantee reliable extrapolation to arbitrary lengths?

No. Each pair repeats after a $2\pi$ angle change, although integer positions need not have any exact common period. A network can specialize to the relative positions seen during training. Score statistics and attention distributions also change when more keys compete.

### How strong is a linear distance penalty?

Let two visible keys have equal content scores but distances 1 and 5. A head subtracts slope $m$ times distance. Divide their normalized probabilities.

$$
\frac{a_{\rm near}}{a_{\rm far}}=\frac{e^{-m}}{e^{-5m}}=e^{4m}.\tag{5}
$$

At $m=\log(2)/4$ the nearer key receives twice the probability. The shared softmax denominator cancels even when other keys are visible.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Frequency scale | rate of rotation | poor local separation | fast phase wrapping |

**Strength.** Order information can enter without a learned table.

**Limitation.** Encoding alone does not determine use of context.

**Time and space.** Rotations need $O(nd)$ work for $n$ tokens of width $d$. Biases can be generated during attention.

## 6. Experiment

Test invariance to a simultaneous shift of both positions. Compare a rotary score and a linear distance penalty.

<details>
<summary>Interpret the result</summary>

Rotations can create oscillatory scores. A linear distance bias has a fixed direction for a given positive slope.

</details>

## 7. Problem set

1. Does relative position guarantee reliable extrapolation to arbitrary lengths?
2. Find entry $(1,1)$ of **Rotated query** by pairing the first row of **Quarter turn** with the first column of **Query**. Predict the output shape first.
3. Test invariance to a simultaneous shift of both positions. Compare a rotary score and a linear distance penalty.

[Work through the calculations](../notebooks/34_position.ipynb) · [Attention Mechanisms](../notes/33_attention.md) · [Decoder-Only Transformers](../notes/37_decoders.md)

Further reading · [Research paper · arXiv 2104.09864](https://arxiv.org/abs/2104.09864)

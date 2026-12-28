# 07.3g · LoRA, QLoRA and Adapters

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/25_lora.md) · [Lecture](../lectures/25_lora.md) · [Notebook](../notebooks/25_lora.ipynb)

**Syllabus coverage.** LoRA / QLoRA / Adapters

## 1. Can a small update change a large pretrained layer?

LoRA learns a product of two narrow matrices while keeping the original projection frozen. A separate update can be stored for each task.

![frozen projection → low-rank branch → combine outputs → task loss](../diagrams/25_lora.svg)

Freeze the main projection. Train a narrow input projection and a second projection back to output width. Add the resulting correction at every position sharing that layer.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d inputs |
| $W$ | d by h base weights |
| $A,B$ | d by r and r by h factors |
| $s$ | scale |
| $G$ | loss derivative in Y |
| $Y$ | layer output, n by h |
| $r$ | inner dimension limiting the rank of the update |
| $\Delta W$ | effective weight correction |

$$
Y=XW+s(XA)B,\quad \Delta W=sAB,\qquad \operatorname{rank}(\Delta W)\le r\tag{1}
$$

Every column of the update lies in the span of $A$. There are $r(d+h)$ trainable coefficients instead of $dh$. Pair the output gradient with $sX(dA)B+sXA(dB)$.

$$
\nabla_A L=sX^\top GB^\top,\qquad \nabla_B L=s(XA)^\top G\tag{2}
$$

QLoRA freezes a quantized base and computes through dequantized blocks while adapting low-rank weights. A bottleneck adapter adds a nonlinear branch $f(XA)B$ to a compatible residual stream. Its nonlinearity generally prevents merging into a single weight matrix.

For the notebook comparison, write a target update as $\sum_j \sigma_j u_jv_j^\top$ with decreasing singular values. The rank-one matrices satisfy $\langle u_iv_i^\top,u_jv_j^\top\rangle_F=(u_i^\top u_j)(v_i^\top v_j)=\mathbf1[i=j]$. Thus truncation after $r$ terms leaves squared Frobenius error $\sum_{j>r}\sigma_j^2$.

## 3. A worked example

Use **Down factor** as the left matrix and **Up factor** as the right. Predict the shape of **Weight update** and compute the top-left entry.

![Down factor times Up factor gives Weight update](../diagrams/matrix/25_lora.svg)

$$
\begin{bmatrix}1\\2\\-1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&-1\end{bmatrix}=\begin{bmatrix}2&-1\\4&-2\\-2&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2)=2$. All rows are multiples of $(2,-1)$, so the update has rank one although it occupies six entries.

## 4. Why initialize just one factor to zero?

Setting $B=0$ preserves the original function. With nonzero $A$ the gradient in $B$ can be nonzero. Setting both to zero kills both gradients.

### How much parameter storage does rank eight require?

For a square layer of width 4096 the update uses $2(4096)(8)=65536$ weights compared with $4096^2=16777216$ in the base. The trainable fraction relative to the base is $1/256$. Base weights remain necessary for inference.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rank | update dimension | missing directions | less memory saved |

**Strength.** Small checkpoints can share a base.

**Assumptions and limitations.** Base activations can still dominate memory. Low rank constrains the update.

**Time and space.** The extra branch costs $O(nr(d+h))$ work and $O(r(d+h))$ parameters.

## 6. Experiment

Approximate a target update by truncated singular value decomposition. Compare measured residual with discarded singular values.

<details>
<summary>Interpret the diagnostic</summary>

The residual reaches zero at full rank. The example product itself has rank one.

</details>

## 7. Problem set

1. Why initialize just one factor to zero?
2. Use **Down factor** as the left matrix and **Up factor** as the right. Predict the shape of **Weight update** and compute the top-left entry.
3. Approximate a target update by truncated singular value decomposition. Compare measured residual with discarded singular values.

[Open the problem set](../notebooks/25_lora.ipynb) · [Fine-Tuning](../notes/21_fine_tuning.md) · [Weight Quantization](../notes/36_quantization.md)

Further reading · [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)

# 06.2d · Pooling Layers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/14_pooling.md) · [Full lecture](../lectures/14_pooling.md) · [Problem set](../notebooks/14_pooling.ipynb)

**Syllabus coverage.** Pooling Layers (Max, Average, Global Average)

## 1. Where does the gradient of a pooled feature go?

A patch contains one bright spot and several dim pixels. Keeping the maximum answers whether a strong feature exists. Averaging instead measures its typical strength.

Pooling summarizes spatial groups. Global average pooling produces one number per channel.

![local window → select or average → reduced map → route gradients](../diagrams/14_pooling.svg)

## 2. Mathematical formulation

For each region either divide the contribution equally or route it to a winner. Reuse those routing weights when differentiating.

| Symbol | Meaning and shape |
|---|---|
| $x$ | flattened input |
| $P$ | window averaging matrix |
| $M$ | one-hot winner matrix |
| $g$ | upstream gradient |
| $y_{\rm avg},y_{\rm max}$ | one pooled value per region |

$$
y_{\rm avg}=Px,\qquad y_{\rm max}=M(x)x\tag{1}
$$

A row of $P$ places equal mass on one window. Away from ties the maximum selector stays locally fixed. Transposing either linear map moves a gradient back to its contributing pixels.

$$
\nabla_x L=P^\top g\quad\text{or}\quad M(x)^\top g\tag{2}
$$

Overlapping windows add their contributions. Global averaging uses one row of weights $1/(HW)$ per channel for an $H$ by $W$ image.

**Key assumptions.** The local max-pooling derivative assumes a unique winner. At ties specify a consistent rule for routing a subgradient.

## 3. A worked example

Find entry $(1,1)$ of **Means** by pairing the first row of **Pool weights** with the first column of **Pixels**. Predict the output shape first.

![Pool weights times Pixels gives Means.](../diagrams/matrix/14_pooling.svg)

$$
\begin{bmatrix}1/2&1/2&0\\0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\4\\2\end{bmatrix}=\begin{bmatrix}5/2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (1/2)(4) + (0)(2)=5/2$. The means are 2.5 and 3. Both maxima are 4, so the middle pixel receives both unit gradients under max pooling.

## 4. What happens if two pixels tie for the maximum?

The maximum is nondifferentiable at the tie. Let $a$ be a convex combination of selectors tied at $x$. Then $a^\top x=\max_j x_j$ and $\max_j z_j\ge a^\top z=\max_j x_j+a^\top(z-x)$ for every $z$. This proves the subgradient inequality. A stored winning index may route everything to one pixel.

### How do overlapping pooling windows share errors?

Average entries 1–2 and 2–3. Suppose both output derivatives equal one.

$$
P=\tfrac12\begin{bmatrix}1&1&0\\0&1&1\end{bmatrix},\qquad P^\top\mathbf1=(1/2,1,1/2)^\top.\tag{4}
$$

The central entry participates twice. For max pooling, only selected sites receive each window's contribution.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window width | spatial compression | little reduction | lost localization |

**Strength.** Aggregation reduces downstream size.

**Limitation.** Spatial detail is irreversible without side information.

**Time and space.** For $L$ windows of $k$ entries, work is $O(Lk)$ and max indices take $O(L)$ space.

## 6. Experiment

Build the winner matrix and compare average and max gradients for a sum of outputs.

<details>
<summary>Interpret the result</summary>

Both backward passes conserve the total incoming gradient since their selector rows sum to one.

</details>

## 7. Problem set

1. What happens if two pixels tie for the maximum?
2. Find entry $(1,1)$ of **Means** by pairing the first row of **Pool weights** with the first column of **Pixels**. Predict the output shape first.
3. Build the winner matrix and compare average and max gradients for a sum of outputs.

[Work through the calculations](../notebooks/14_pooling.ipynb) · [Padding & Stride](../notes/13_padding_stride.md) · [Classic CNN Architectures](../notes/16_classic_cnns.md)

Further reading · [Research paper · arXiv 1312.4400](https://arxiv.org/abs/1312.4400)

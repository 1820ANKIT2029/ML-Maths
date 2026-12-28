# 06.9h · Gradient Clipping

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/66_gradient_clipping.md) · [Full lecture](../lectures/66_gradient_clipping.md) · [Problem set](../notebooks/66_gradient_clipping.ipynb)

**Syllabus coverage.** Gradient Clipping

## 1. Can we bound a large update while preserving its direction?

A long unrolled sequence can yield one enormous gradient. Applying the usual learning rate may destroy a useful solution.

Global norm clipping rescales all gradient entries by the same factor when their combined norm exceeds a threshold.

![compute gradients → measure global norm → rescale together → optimizer step](../diagrams/66_gradient_clipping.svg)

## 2. Mathematical formulation

Measure the norm after assembling all gradient components. If it exceeds the allowed radius, rescale every component by the same factor before the optimizer step.

| Symbol | Meaning and shape |
|---|---|
| $g$ | stacked gradient column |
| $c$ | positive clip threshold |
| $\eta$ | SGD learning rate |
| $I$ | identity |
| $w,w^+$ | weights before and after the step |
| $u$ | candidate projected gradient |

$$
\tilde g=\min(1,c/\|g\|_2)Ig,\qquad w^+=w-\eta\tilde g\tag{1}
$$

Leave a zero gradient unchanged. For nonzero gradients outside the ball, minimize squared distance to the original subject to norm at most $c$. At fixed length, maximizing the inner product gives the closest point.

$$
\tilde g=\arg\min_{\|u\|_2\le c}\|u-g\|_2^2,\qquad\|w^+-w\|_2\le\eta c\tag{2}
$$

Cauchy–Schwarz makes the optimal vector parallel to $g$. At length $r$ the squared distance is then $(r-\|g\|_2)^2$, minimized over $[0,c]$ at $r=\min(c,\|g\|_2)$. The SGD step has length $\eta r$. This last bound applies to plain SGD. Momentum and adaptive denominators can change the final parameter step. With mixed precision undo loss scaling before measuring the norm.

**Key assumptions.** The bound on parameter displacement assumes plain SGD. Clip the combined gradient after any loss scaling has been undone.

## 3. A worked example

Find entry $(1,1)$ of **Clipped** by pairing the first row of **Scale map** with the first column of **Gradient**. Predict the output shape first.

![Scale map times Gradient gives Clipped.](../diagrams/matrix/66_gradient_clipping.svg)

$$
\begin{bmatrix}2/5&0\\0&2/5\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\4\end{bmatrix}=\begin{bmatrix}6/5\\8/5\end{bmatrix}\tag{3}
$$

The first entry is $(2/5)(3) + (0)(4)=6/5$. The input norm is 5. At threshold 2 the output is $(1.2,1.6)$, preserving the ratio of components.

## 4. Why can coordinate clipping change direction?

Clamping both coordinates of $(3,4)$ to magnitude 2 gives $(2,2)$ whose norm exceeds 2. The original ratio $3/4$ changed to one. Coordinate bounds describe a box rather than a Euclidean ball.

### Should clipping happen before or after averaging?

Use scalar gradients $10,-2$ and threshold 1. Let $C$ project onto the interval $[-1,1]$.

$$
C((10-2)/2)=1,\qquad [C(10)+C(-2)]/2=0.\tag{4}
$$

The first rule bounds the aggregate step. The second also limits individual examples before they interact, changing their relative influence.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Norm threshold | gradient radius | frequent understeps | uncontrolled spikes |

**Strength.** Controls occasional large gradients.

**Limitation.** Clipping cannot repair nonfinite gradients.

**Time and space.** Two passes over $p$ parameters cost $O(p)$ time and constant additional scalar storage.

## 6. Experiment

Compare componentwise and global clipping as the input norm grows. Check the magnitude bound and direction.

<details>
<summary>Interpret the result</summary>

Global clipping should produce a flat norm after the threshold. The coordinatewise rule plateaus above it.

</details>

## 7. Problem set

1. Why can coordinate clipping change direction?
2. Find entry $(1,1)$ of **Clipped** by pairing the first row of **Scale map** with the first column of **Gradient**. Predict the output shape first.
3. Compare componentwise and global clipping as the input norm grows. Check the magnitude bound and direction.

[Work through the calculations](../notebooks/66_gradient_clipping.ipynb) · [Backpropagation Through Time](../notes/25_bptt.md) · [Gradient Descent and Optimizers](../notes/05_optimizers.md)

Further reading · [Research paper · arXiv 1211.5063](https://arxiv.org/abs/1211.5063)

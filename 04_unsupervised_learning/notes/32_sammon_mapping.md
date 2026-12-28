# 04.3.j · Sammon Mapping

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/32_sammon_mapping.ipynb)

## 1. How large should the final map be?

A sketch preserves the order of landmarks but has the wrong scale. Before changing their relative positions, we can ask which uniform enlargement minimizes weighted distortion.

Sammon mapping emphasizes errors in short pairwise distances.

```text
pair A: error 1, target 1 -> 1 / 1 -> 1.00
pair B: error 1, target 4 -> 1 / 4 -> 0.25
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $D,d$ | Input and embedded distance matrices |
| $Y$ | Output coordinates $n\times r$ |
| $C$ | Sum of input distances over unordered pairs |
| $A$ | Symmetric gradient coefficients with zero diagonal |

$$
d_{ij}=\|y_i-y_j\|,\qquad A_{ij}=\frac{d_{ij}-D_{ij}}{D_{ij}d_{ij}}\qquad\tag{1}
$$

The pairwise error is $d_{ij}-D_{ij}$ in the original distance units. The outer division by $C$ makes the stress invariant to a common rescaling of both distance matrices. The inverse target weight controls which pairs dominate.

$$
E=\frac1C\sum_{i<j}\frac{(d_{ij}-D_{ij})^2}{D_{ij}}\qquad\tag{2}
$$

Differentiating $d_{ij}$ gives $(y_i-y_j)/d_{ij}$. Collecting pair contributions yields $\nabla_YE=2[\operatorname{diag}(A\mathbf1)-A]Y/C$. Subtract a scaled gradient, reducing the step until stress falls. Merge duplicates and safeguard coincident map points. Centering removes translation drift.

## 3. Solving analytically for scale

Index distinct pairs by $p$. Let $D_p>0$ denote target lengths and $d_p$ the current lengths. Scaling coordinates by $s\ge0$ replaces each distance by $s d_p$. Differentiating the stress with normalization $C=\sum_p D_p$ gives

$$
E'(s)=\frac2C\left(s\sum_p d_p^2/D_p-\sum_p d_p\right),\qquad s^*=\frac{\sum_p d_p}{\sum_p d_p^2/D_p}.\qquad\tag{3}
$$

If every $d_p=0$, the map stays collapsed for every scale and $E=1$. Otherwise $E''(s)=2\sum_p d_p^2/D_p\,/C>0$, so $s^*>0$ is the unique minimizing scale. Changing scale optimally leaves neighbor order unchanged while reducing stress whenever the original scale was suboptimal.

## 4. A worked example

![Inverse distances multiplied by Squared errors gives Weighted error.](../diagrams/32_sammon_mapping.svg)

Find entry $(1,1)$ of **Weighted error**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}5/4\end{bmatrix}\qquad\tag{4}
$$

Two illustrative pairs at distances 1 and 4 each have absolute error 1. They contribute 1 and 0.25 before normalization. The shorter pair carries four times the weight.

## 5. Algorithm and assumptions

1. Compute positive target distances.
2. Weight squared residuals by inverse target distance.
3. Move coordinates downhill with a step-size check.

**When to use it.** Small datasets where local distance magnitudes matter. Positive nonzero dissimilarities are reliable.

**A point to watch.** Dividing by the fitted distance in the loss changes the objective.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Compare short-distance residuals and global stress against the initial map.

**Question for the experiment.** Does extending descent change local trustworthiness even when the weighted stress improves? Explain using scale invariance of ranks.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Step size | Coordinate change | Slow descent | Overshoot |
| Iterations | Refinement | High stress | Diminishing returns |

**Strengths (Pros):**

- Preserves local lengths
- Explicit distortion

**Weaknesses (Cons):**

- Sensitive to duplicates
- Local minima

**Time & Space Complexity:** Each gradient evaluation costs $O(n^2r)$ time and $O(n^2+nr)$ storage with matrix operations. A new object needs optimization or an extension.

</details>

## 7. Problems

1. If two pairs have the same relative error, does the shorter pair still contribute more?
2. Derive the optimal scale and show why rescaling cannot improve the rank order of neighbors.
3. Verify that the proposed scale beats two nearby alternatives for three pairs.

<details>
<summary>Solution to problem 1</summary>

No. With error $eD$ the weighted term is $e^2D$, so the longer pair contributes more for equal relative error.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/32_sammon_mapping.ipynb) · [MDS (Multidimensional Scaling)](31_mds.md) · [Hessian LLE](30_hessian_lle.md)

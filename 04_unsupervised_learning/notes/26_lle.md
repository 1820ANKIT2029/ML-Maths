# 04.3.d · Locally Linear Embedding (LLE)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/26_lle.ipynb)

## 1. What if a point lies beyond its neighbors?

A thermometer at the end of a valley is outside the interval spanned by two other sensors. Interpolating with positive weights cannot recover its position, but extrapolation can.

LLE describes a point by weights on nearby points and preserves those weights in a new map.

```text
left (0,2) -------- query (3,2) -- right (4,2)
weight 0.25                        weight 0.75
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $D_i$ | Local matrix of $k$ neighbor differences from $x_i$ |
| $G_i$ | Local Gram matrix $D_iD_i^\top$ |
| $W$ | Sparse reconstruction matrix $n\times n$ |
| $Y$ | Coordinates $n\times r$ |

$$
x_i\approx\sum_j W_{ij}x_j,\qquad W\mathbf1=\mathbf1\qquad\tag{1}
$$

For row $i$, put $(x_j-x_i)^\top$ in the rows of $D_i$ for the selected neighbors. The row of $W$ has zero entries for all other observations. The matrix $(I-W)Y$ measures the violation of those same reconstruction equations in the map.

$$
\min_{Y^\top Y=I,\ Y^\top\mathbf1=0}\|(I-W)Y\|_F^2\qquad\tag{2}
$$

With $\mathbf1^\top w=1$, the reconstruction minus $x_i$ is $D_i^\top w$. Its squared norm plus a ridge penalty $\gamma\|w\|^2$ equals $w^\top A_iw$ for $A_i=G_i+\gamma I_k$. Take $\gamma=0$ if $G_i$ is positive definite, or $\gamma>0$ to make the solve unique on singular patches. Stationarity gives $A_iw=\alpha\mathbf1$. Solve $A_iv=\mathbf1$ and normalize $w=v/(\mathbf1^\top v)$ to satisfy the constraint. Positive ridge can sacrifice exact reconstruction.

Scatter the weights into $W$. Then $M=(I-W)^\top(I-W)$ kills $\mathbf1$. In an orthonormal eigenbasis $u_j$ of $\mathbf1^\perp$, the cost is $\operatorname{tr}(Y^\top MY)=\sum_j\lambda_j\|Y^\top u_j\|^2$. The squared projection lengths lie in $[0,1]$ and sum to $r$. Putting this mass on the $r$ smallest eigenvalues gives the minimum, attained by taking those eigenvectors as columns. Extra zero modes can leave the layout ambiguous.

## 3. Why the weights can be negative

Let $x_1<x_2$ be neighbors on a line. Solving $x=w_1x_1+w_2x_2$ with $w_1+w_2=1$ gives

$$
w_1=\frac{x_2-x}{x_2-x_1},\qquad w_2=\frac{x-x_1}{x_2-x_1}.\qquad\tag{3}
$$

Both weights are nonnegative exactly on $[x_1,x_2]$ because the common denominator is positive. For $x=3$ and neighbors 0 and 2 the weights are $-1/2$ and $3/2$. Clipping them to the probability simplex would introduce residual error. Small neighbor separation can make the weights very large, explaining the role of regularization.

## 4. A worked example

![Weights multiplied by Neighbor rows gives Rebuilt row.](../diagrams/26_lle.svg)

Find entry $(1,1)$ of **Rebuilt row**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1/4&3/4\end{bmatrix}\quad\times\quad\begin{bmatrix}0&2\\4&2\end{bmatrix}=\begin{bmatrix}3&2\end{bmatrix}\qquad\tag{4}
$$

The combination gives $(3,2)$. Translating both neighbors by $(1,1)$ gives $(4,3)$ because the weights sum to one. Local weights may also be negative.

## 5. Algorithm and assumptions

1. Choose k neighbors.
2. Solve a constrained reconstruction per row.
3. Embed using low nonconstant eigenvectors.

**When to use it.** Smooth densely sampled manifolds. Overlapping patches are approximately flat.

**A point to watch.** Good local reconstruction need not give a faithful global layout.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Inspect neighborhood preservation for several patch sizes.

**Question for the experiment.** Do larger neighborhoods improve trustworthiness or introduce shortcuts? Look for distortions near boundaries.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbors | Patch width | Unstable patches | Curvature bias |
| Regularization | Gram stabilization | Singular solves | Uniform weights |

**Strengths (Pros):**

- Local affine structure
- Sparse weights

**Weaknesses (Cons):**

- Sensitive to sampling
- Can collapse regions

**Time & Space Complexity:** Beyond neighbor search, local solves cost $O(n(k^2d+k^3))$. Dense eigenanalysis adds $O(n^3)$ time and $O(n^2)$ space. A query needs a local solve and weighted average.

</details>

## 7. Problems

1. Why impose a row sum of one?
2. Derive the exact two-neighbor solution and identify the interval where both weights are nonnegative.
3. Solve the augmented system and verify exact reconstruction after shifting every position by 10.

<details>
<summary>Solution to problem 1</summary>

Translating each neighbor by $a$ then translates the estimate by $a\sum_jW_{ij}=a$ and leaves the residual unchanged.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/26_lle.ipynb) · [Isomap](25_isomap.md) · [Laplacian Eigenmaps](27_laplacian_eigenmaps.md)

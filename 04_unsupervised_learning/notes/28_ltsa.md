# 04.3.f · LTSA (Local Tangent Space Alignment)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/28_ltsa.ipynb)

## 1. How can local maps agree without sharing an orientation?

Two surveyors map the same neighborhood with axes pointing in opposite directions. Their charts should impose identical constraints on the final map.

LTSA aligns local tangent coordinates into a global embedding.

```text
chart A   [ 1 2 3 4 ]
chart B       [ 3 4 5 6 ]
                ^ ^   overlap aligns both charts
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $S_i$ | Selector $k\times n$ for patch $i$ |
| $U_i$ | Leading $r$ left singular vectors of the centered patch |
| $G_i$ | Local constant and tangent basis |
| $Y$ | Global coordinates $n\times r$ |

$$
G_i=[\mathbf1_k/\sqrt{k},U_i],\quad P_i=I_k-G_iG_i^\top\qquad\tag{1}
$$

The product $S_iY$ extracts the rows assigned to one chart. Each column of $U_i$ is a direction of variation over the $k$ neighbors. Projecting out both these directions and the constant vector allows each chart to shift and rotate within the global map.

$$
\min_{Y^\top Y=I,\ Y^\top\mathbf1=0}\sum_i\|P_iS_iY\|_F^2\qquad\tag{2}
$$

Assume the centered patch has at least $r$ positive singular values. Its corresponding left singular vectors are perpendicular to $\mathbf1$, so $G_i^\top G_i=I$. The columns of $G_i$ span all affine functions of the tangent coordinates. Minimizing $\|S_iY-G_iC\|_F^2$ gives the normal equations $G_i^\top G_iC=G_i^\top S_iY$, leaving residual $P_iS_iY$. A nonzero residual is possible only if $k>r+1$. Since $P_i$ is a symmetric projector, the global matrix is $\sum_i S_i^\top P_i S_i$. Call this matrix $M$. Each patch kills constants, so $M\mathbf1=0$. As in LLE, minimizing $\operatorname{tr}(Y^\top MY)$ selects the $r$ smallest eigenvectors on $\mathbf1^\perp$.

## 3. Invariance under a change of tangent basis

Let $U$ contain orthonormal centered tangent coordinates for $k$ neighbors and $R$ be an orthogonal matrix acting on their columns. Because $RR^\top=I$, the residual projector satisfies

$$
P'=I-\mathbf1\mathbf1^\top/k-(UR)(UR)^\top=I-\mathbf1\mathbf1^\top/k-UU^\top=P.\qquad\tag{3}
$$

The global cost therefore depends on the tangent subspace alone. A sign flip or a rotation inside that subspace changes no alignment penalty. Choosing a different subspace can change every fitted coordinate.

## 4. A worked example

![Local contrast multiplied by Affine chart gives Residual test.](../diagrams/28_ltsa.svg)

Find entry $(1,1)$ of **Residual test**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&-2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&-1\\1&0\\1&1\end{bmatrix}=\begin{bmatrix}0&0\end{bmatrix}\qquad\tag{4}
$$

Both chart columns vanish under this contrast. Dividing the contrast by $\sqrt6$ gives a unit normal to the chart. A proposed coordinate $(0,1,4)$ has contrast 2 and residual energy $4/6$.

## 5. Algorithm and assumptions

1. Center each k-point patch.
2. Extract local tangent directions by SVD.
3. Align overlapping charts by an eigenproblem.

**When to use it.** Smooth manifolds with a clear intrinsic dimension. Each patch has enough samples and a visible singular-value gap.

**A point to watch.** Left singular vectors index patch points. Right vectors live in feature space.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Check stability when changing patch size.

**Question for the experiment.** Which neighborhood size gives reliable tangent estimates without flattening the bends of the roll?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbors | Chart support | Rank deficiency | Nonlocal patches |
| Tangent rank | Local dimension | Drops directions | Fits noise |

**Strengths (Pros):**

- Adapts local orientation
- Affine alignment

**Weaknesses (Cons):**

- Needs dense sampling
- Unstable tangent estimates

**Time & Space Complexity:** Thin local SVDs cost $O(nkd\min(k,d))$ time. A dense alignment solve costs $O(n^3)$ time and $O(n^2)$ space. New rows require an extension or refit.

</details>

## 7. Problems

1. Why include a constant column in each chart?
2. Prove that a local rotation leaves the alignment cost unchanged.
3. Form a two-axis chart on four points. Rotate it and check both the projector and its action on the original chart.

<details>
<summary>Solution to problem 1</summary>

It absorbs the local translation. Without it, neighborhoods would have to share the same origin.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/28_ltsa.ipynb) · [Laplacian Eigenmaps](27_laplacian_eigenmaps.md) · [Diffusion Maps](29_diffusion_maps.md)

For the local alignment construction see [Zhang and Zha on LTSA](https://arxiv.org/abs/cs/0212008).

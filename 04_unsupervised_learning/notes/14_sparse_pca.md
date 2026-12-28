# 04.2.c · Sparse PCA

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/14_sparse_pca.ipynb)

## 1. What makes a loading exactly zero?

A researcher wants to name a component using only a few measurements. A small nonzero coefficient still requires measuring that variable. We need a reason for coefficients to vanish.

Sparse PCA builds components that involve only a subset of features.

```text
dense signal   [2.5   .2   1.5]
threshold .5     |     |     |
sparse part    [2.0    0   1.0]
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $A$ | Centered inputs |
| $U$ | Training factors $n\times r$ |
| $V$ | Loading rows $r\times d$ |
| $\alpha,\rho$ | Sparsity and scoring penalties |

$$
A\approx UV,\qquad \|U_{:j}\|_2\le1\qquad\tag{1}
$$

The estimate for feature $j$ on row $i$ is $\sum_a U_{ia}V_{aj}$. Bounding column lengths of $U$ matters because otherwise multiplying $U$ by a large constant and dividing $V$ by it would shrink the penalty without changing the reconstruction.

$$
J=\tfrac12\|A-UV\|_F^2+\alpha\sum_{j,k}|V_{jk}|\qquad\tag{2}
$$

Holding $U$ fixed gives one lasso per input column. For orthonormal $U$, expanding the square yields soft thresholding of $U^\top A$ at $\alpha$. Holding $V$ fixed gives constrained least squares. Alternation is not jointly convex. For a centered query $x$, minimize $\|x-V^\top z\|^2/2+\rho\|z\|^2/2$. Its gradient $V(V^\top z-x)+\rho z$ gives $(VV^\top+\rho I)z=Vx$. With $\rho>0$ this is uniquely solvable even for dependent loading rows.

## 3. One coordinate with arbitrary scale

Hold all other terms fixed. Let $r$ be a column of residuals after removing the other terms, $u$ a nonzero score column and $v$ its scalar loading. Dropping constants leaves

$$
f(v)=\tfrac12(u^\top u)v^2-(u^\top r)v+\alpha |v|.\qquad\tag{3}
$$

If the score column were zero, only $\alpha|v|$ would remain and we could choose $v=0$. For a nonzero column, at zero the left derivative is $-u^\top r-\alpha$ and the right derivative is $-u^\top r+\alpha$. They bracket zero precisely when $|u^\top r|\le\alpha$. Else solve on the appropriate side to get

$$
v^*=\frac{\operatorname{sign}(u^\top r)\max(|u^\top r|-\alpha,0)}{u^\top u}.\qquad\tag{4}
$$

## 4. A worked example

![Scores U multiplied by Sparse loadings gives Reconstruction.](../diagrams/14_sparse_pca.svg)

Find entry $(1,1)$ of **Reconstruction**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0&1\\0&3&0\end{bmatrix}=\begin{bmatrix}2&0&1\\0&3&0\end{bmatrix}\qquad\tag{5}
$$

With identity scores, loadings equal reconstructed rows. If the original first row was $(2.5,0.2,1.5)$, subtracting 0.5 from magnitudes and clipping at zero gives the first loading row.

## 5. Algorithm and assumptions

1. Center features.
2. Alternate score and sparse loading updates.
3. Estimate new scores by regularized projection.

**When to use it.** Interpretable low-rank analysis of wide correlated data. A small group of variables explains each trend.

**A point to watch.** Ordinary PCA explained-variance ratios cannot simply be added for overlapping axes.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Track nonzero loadings alongside held-out error.

**Question for the experiment.** How much does validation reconstruction error change as more loadings become exactly zero?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| alpha | Sparsity | Dense factors | All zeros |
| Rank | Components | Merged effects | Redundancy |

**Strengths (Pros):**

- Readable loadings
- Flexible dictionary

**Weaknesses (Cons):**

- Nonunique axes
- Tuning needed

**Time & Space Complexity:** A dense factor-gradient pass costs $O(ndr)$ time and $O(nd+nr+rd)$ storage. With precomputed scoring map, transform in $O(dr)$.

</details>

## 7. Problems

1. When can a direct dot product recover the code from the loading rows?
2. Derive a coordinate update when the score column has norm below one.
3. Check the update against a grid search for two penalty values, one giving an exact zero.

<details>
<summary>Solution to problem 1</summary>

With orthonormal loading rows and no scoring penalty, $VV^\top=I$ and the solve reduces to $z=Vx$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/14_sparse_pca.ipynb) · [Kernel PCA](13_kernel_pca.md) · [Incremental PCA](15_incremental_pca.md)

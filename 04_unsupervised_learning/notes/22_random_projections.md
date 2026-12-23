# 04.2.k · Random Projections (Johnson-Lindenstrauss)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/22_random_projections.ipynb)

## 1. How reliable is an unbiased projected distance?

Two points are separated by one unit. Many projections may give mean squared separation one, yet a particular projection could place them far too close.

Random projections compress rows using a fixed random matrix.

```text
original  (1,2,0) --- squared distance 3 --- (0,1,1)
               |           same R               |
projected    (1,2) --- squared distance 1 --- (1,1)
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $R$ | Projection $d\times r$ with independent $\mathcal N(0,1/r)$ entries |
| $u$ | Difference of two input vectors |
| $\epsilon$ | Relative squared-distance tolerance |
| $\delta$ | Failure probability |

$$
Y=XR,\qquad E\|R^\top u\|^2=\|u\|^2\qquad\tag{1}
$$

Use $u=x_i-x_j$ for one pair. The same random matrix acts on both rows, so their difference after projection is $R^\top u$. The two inequalities express a desired distance-preservation event and do not imply that every draw succeeds. The diagram uses a hand-picked map to illustrate this possibility.

$$
(1-\epsilon)\|u\|^2\le\|R^\top u\|^2\le(1+\epsilon)\|u\|^2\qquad\tag{2}
$$

Each projected coordinate has variance $\|u\|^2/r$. Summing $r$ expectations recovers the original squared length. Gaussian concentration and a union bound over pairs give sufficient width $O(\epsilon^{-2}\log(n/\delta))$ for $0<\epsilon<1$. This is a probabilistic guarantee. Draw and freeze the matrix without gradient fitting.

## 3. The variance of a projected length

For a fixed nonzero difference $u$ and independent Gaussian entries of $R$ with variance $1/r$ and mean zero, each coordinate of $\sqrt r R^\top u/\|u\|$ is independently standard normal. Call these coordinates $g_j$.

$$
T=\frac{\|R^\top u\|^2}{\|u\|^2}=\frac1r\sum_{j=1}^r g_j^2,\qquad \operatorname{Var}(T)=\frac{3-1}{r}.\qquad\tag{3}
$$

The fourth moment of a standard normal is 3 and its second moment is 1. Independence removes cross covariances. Quadrupling the dimension therefore halves the standard deviation of squared length for a fixed pair.

## 4. A worked example

![Two rows multiplied by Fixed map gives Projected.](../diagrams/22_random_projections.svg)

Find entry $(1,2)$ of **Projected**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&2&0\\0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix}=\begin{bmatrix}1&2\\1&1\end{bmatrix}\qquad\tag{4}
$$

The input squared distance is 3. This illustrative fixed map gives rows $(1,2)$ and $(1,1)$, squared distance 1. One small map can distort a particular pair substantially.

## 5. Algorithm and assumptions

1. Choose output width r.
2. Draw one scaled random map.
3. Reuse it for every future row.

**When to use it.** Wide numeric vectors and approximate neighbor search. Distances on a finite fixed dataset are the target.

**A point to watch.** Redrawing the map at prediction breaks coordinate alignment.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Inspect the distribution of relative pairwise distortions.

**Question for the experiment.** As width grows, does the typical distortion decrease as quickly as the largest distortion?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Width | Projected dimensions | Distorted distances | Little compression |
| Map density | Nonzero fraction | Rare coordinates lost | More products |

**Strengths (Pros):**

- No basis training
- Fast application

**Weaknesses (Cons):**

- Random distortion
- Weak interpretability

**Time & Space Complexity:** Drawing costs $O(dr)$ time and storage. Dense projection costs $O(ndr)$ per batch and $O(dr)$ per row.

</details>

## 7. Problems

1. Would a projection with unit-variance entries preserve length in expectation?
2. Derive the variance of the squared length ratio. Explain why this alone gives no simultaneous guarantee for every pair.
3. Simulate the ratio at widths 8 and 32. Check empirical variances against the theoretical values.

<details>
<summary>Solution to problem 1</summary>

The expected squared length becomes $r\|u\|^2$. Variance $1/r$ removes that factor.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/22_random_projections.ipynb) · [Singular Value Decomposition (SVD / Truncated SVD)](21_svd.md) · [Non-negative Matrix Factorization (NMF)](20_nmf.md)

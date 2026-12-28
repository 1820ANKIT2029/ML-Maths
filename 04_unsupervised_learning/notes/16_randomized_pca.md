# 04.2.e · Randomized PCA

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/16_randomized_pca.ipynb)

## 1. Why make extra passes over a large matrix?

We want an accurate principal direction using a random starting vector. A second pass costs time, but it can make a noisy estimate much easier to separate from the remaining directions.

Randomized PCA estimates a leading subspace using random probes.

```text
A (n x d) -> random probe -> Q (n x l)
    |                         |
    +------------------> B = Q^T A -> small SVD
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $A$ | Centered input |
| $\Omega$ | Random matrix $d\times l$ with $l=r+p$ for rank $r$ and oversampling $p$ |
| $Q$ | Orthonormal basis of $A\Omega$ |
| $B$ | Reduced matrix $Q^\top A$ |

$$
A\approx Q B,\qquad B=\tilde U\Sigma V^\top\qquad\tag{1}
$$

The matrix $Q$ has $n$ rows and at most $l$ orthonormal columns. $Q^\top A$ expresses the data in a smaller basis for the sampled column space. The approximate left singular vectors are $Q\tilde U$ while the columns of $V$ still describe original features.

$$
\min_{\operatorname{rank}(F)\le r}\|A-F\|_F^2\qquad\tag{2}
$$

For any candidate $QG$, split error into orthogonal parts $(I-QQ^\top)A$ and $Q(Q^\top A-G)$. Since $Q^\top Q=I$, the second term has squared norm $\|B-G\|_F^2$. For any rank-at-most-$r$ candidate $G$, projecting $B$ onto the row space of $G$ is at least as accurate. By the PCA trace argument for $B^\top B$, the best subspace is spanned by the leading right singular vectors of $B$. This yields the truncated SVD inside the sampled range. Power iterations apply $AA^\top$ to emphasize dominant singular values, with reorthogonalization for stability.

## 3. The spectral gap controls the gain

Let $A=U\Sigma V^\top$ and let $g$ be a random vector with a nonzero component along the leading right singular vector. After $q$ power steps,

$$
(AA^\top)^qAg=U\Sigma^{2q+1}V^\top g\qquad\tag{3}
$$

using the thin decomposition. Relative to the first coefficient the second is multiplied by $(\sigma_2/\sigma_1)^{2q+1}$ compared with its starting ratio in $V^\top g$. A ratio of one half becomes one eighth after one step. Equal singular values give no preference between the tied directions.

## 4. A worked example

![Data A multiplied by Probe gives Sketch.](../diagrams/16_randomized_pca.svg)

Find entry $(3,1)$ of **Sketch**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}3&0\\0&1\\-3&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}3\\1\\-4\end{bmatrix}\qquad\tag{4}
$$

The sampled column is $(3,1,-4)^\top$. Dividing by $\sqrt{26}$ gives a unit basis vector. A single probe can only span one direction regardless of the input rank.

## 5. Algorithm and assumptions

1. Multiply centered data by random columns.
2. Orthonormalize the sampled range.
3. Factor the small projected matrix.

**When to use it.** Large dense matrices with fast singular-value decay. Leading directions dominate the remaining spectrum.

**A point to watch.** The random probes find a range. They are not the final principal axes.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Compare reconstruction and subspace agreement across seeds.

**Question for the experiment.** How much does an extra power step reduce validation error? What spectrum could explain diminishing gains?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Oversampling | Extra probes | Misses directions | Larger factorization |
| Power steps | Spectral separation | Poor weak gap | More passes |

**Strengths (Pros):**

- Low-rank speed
- Small workspace

**Weaknesses (Cons):**

- Random variability
- Extra data passes

**Time & Space Complexity:** With $q$ power steps, work is $O((q+1)ndl+(n+d)l^2)$ and extra storage $O((n+d)l)$. Project in $O(dr)$.

</details>

## 7. Problems

1. What if the random range already contains every column of the input?
2. Explain where the exponent $2q+1$ comes from and what happens when the two largest singular values tie.
3. Measure the second-to-first coefficient ratio on a diagonal matrix through three successive powers.

<details>
<summary>Solution to problem 1</summary>

Then $QQ^\top A=A$. All remaining approximation error comes from rank truncation.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/16_randomized_pca.ipynb) · [Incremental PCA](15_incremental_pca.md) · [Linear Discriminant Analysis (LDA)](17_lda.md)

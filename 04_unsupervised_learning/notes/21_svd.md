# 04.2.j · Singular Value Decomposition (SVD / Truncated SVD)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/21_svd.ipynb)

## 1. How well can a low-rank model act on every input?

A compressed matrix may approximate the data well on average. A stricter requirement asks for the largest error over every unit vector we might multiply by that matrix.

SVD decomposes a matrix into paired input and output directions ordered by strength.

```text
diag(4,2) = diag(4,0) + diag(0,2)
             keep          omit
          energy 16     error 4
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $U,V$ | Orthonormal left and right singular vectors |
| $\Sigma$ | Diagonal singular values $\sigma_j$ in descending order |
| $r$ | Retained rank |
| $Z$ | Compressed scores |

$$
X=U\Sigma V^\top,\qquad Z=XV_r=U_r\Sigma_r\qquad\tag{1}
$$

The expansion $X=\sum_j\sigma_j u_jv_j^\top$ writes a matrix as a sum of rank-one layers. Each layer has squared Frobenius norm $\sigma_j^2$. Ordering the singular values therefore orders the amount of squared energy in these layers.

$$
\min_{\operatorname{rank}(B)\le r}\|X-B\|_F^2=\sum_{j>r}\sigma_j^2\qquad\tag{2}
$$

The eigenvectors of $X^\top X$ give $v_j$ with eigenvalues $\sigma_j^2$. For positive singular values $u_j=Xv_j/\sigma_j$. Orthogonality makes the squared errors of discarded rank-one terms add. For any candidate $B$ let $P$ project onto its row space. The error splits as $X(I-P)+(XP-B)$, whose terms have orthogonal rows across the two subspaces. Hence $\|X-B\|_F^2\ge\|X\|_F^2-\sum_j\sigma_j^2\|Pv_j\|^2$. The weights are in $[0,1]$ and sum to at most $r$. Allocating them to the largest squared singular values retains the most energy. Taking $P=V_rV_r^\top$ and $B=XP=U_r\Sigma_r V_r^\top$ attains this bound. Truncated SVD can operate directly on uncentered rows.

## 3. A lower bound for worst-case error

Let $B$ have rank at most $r$ and assume $r<\operatorname{rank}(X)$. Inside the span of the first $r+1$ right singular vectors there is a unit vector $v$ with $Bv=0$, since $B$ cannot map that many directions independently. Write $a_j$ for its coefficients.

$$
\|X-B\|_2^2\ge\|(X-B)v\|^2=\sum_{j=1}^{r+1}\sigma_j^2 a_j^2\ge\sigma_{r+1}^2.\qquad\tag{3}
$$

The matrix norm here is the largest output length on unit inputs. The truncated SVD attains this bound because its residual has largest singular value $\sigma_{r+1}$. The Frobenius loss counts every discarded direction instead.

## 4. A worked example

![Scores multiplied by First axis gives Rank one.](../diagrams/21_svd.svg)

Find entry $(1,1)$ of **Rank one**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}4\\0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\end{bmatrix}=\begin{bmatrix}4&0\\0&0\end{bmatrix}\qquad\tag{4}
$$

For diagonal $X$ with entries 4 and 2, the first rank-one term keeps 16 of 20 squared units. The discarded squared error is 4.

## 5. Algorithm and assumptions

1. Choose centered or raw data.
2. Compute singular directions and strengths.
3. Keep r components and multiply factors.

**When to use it.** Low-rank compression and sparse document matrices. A few singular directions carry useful energy.

**A point to watch.** Raw SVD includes the effect of the feature means.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Compare squared residuals with discarded singular energy.

**Question for the experiment.** How does validation reconstruction change with rank? Which norm does the reported metric measure after normalization?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rank | Stored axes | Lost energy | High storage |
| Power iterations | Approximation quality | Weak separation | Extra passes |

**Strengths (Pros):**

- Optimal rank truncation
- Works without centering

**Weaknesses (Cons):**

- Dense factors
- Scale sensitivity

**Time & Space Complexity:** Dense SVD takes $O(nd\min(n,d))$ time and $O(nd)$ thin storage. Retained factors take $O((n+d)r)$ storage. Project in $O(dr)$.

</details>

## 7. Problems

1. What fraction of squared energy survives in the example?
2. Use a null vector to prove the optimal worst-case error of a rank-r approximation.
3. Compare spectral and Frobenius errors for rank one with singular values 5, 3 and 2.

<details>
<summary>Solution to problem 1</summary>

The ratio is $16/(16+4)=0.8$. This is energy about the origin unless the matrix was centered.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/21_svd.ipynb) · [Non-negative Matrix Factorization (NMF)](20_nmf.md) · [Random Projections (Johnson-Lindenstrauss)](22_random_projections.md)

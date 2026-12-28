# 12.6c · Dimension Reduction for Visualization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/15_visual_projection.md) · [Lecture](../lectures/15_visual_projection.md) · [Notebook](../notebooks/15_visual_projection.ipynb)

**Syllabus coverage.** Dim Reduction for Visualization (8 methods)

## 1. What can a two-dimensional map tell us about high-dimensional data?

A projection trades some relationships for others. PCA preserves as much linear variance as possible. Neighborhood methods emphasize local structure. Check the property a plot preserves before interpreting apparent clusters.

![Dimension Reduction for Visualization · The first two axes retain 13 of 14.2 variance units. The discarded direction could still contain important label information.](../diagrams/15_visual_projection.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | centered n by d data |
| $U,\Sigma,V$ | singular vectors and diagonal singular values |
| $V_k$ | first k right singular vectors |
| $Z$ | display coordinates |

$$
X=U\Sigma V^\top,\qquad Z=XV_k,\qquad \hat X=ZV_k^\top\tag{1}
$$

Orthonormal directions preserve squared lengths within the chosen subspace. Projecting onto the largest singular directions gives the best rank-k reconstruction under squared error. The discarded orthogonal components contribute independently.

$$
\|X-\hat X\|_F^2=\sum_{j>k}\sigma_j^2,\qquad r_k=\frac{\sum_{j\le k}\sigma_j^2}{\sum_j\sigma_j^2}\tag{2}
$$

The retained ratio is defined for positive total variance. For nonlinear maps inspect nearest-neighbor preservation and seed stability instead. Avoid using a test visualization to choose preprocessing.

## 3. A worked example

Multiply **Centered points** by **First axis**. Predict the shape of **Coordinates** and compute its top-left entry.

![Centered points times First axis gives Coordinates](../diagrams/matrix/15_visual_projection.svg)

$$
\begin{bmatrix}-2&1\\0&-2\\2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}-2\\0\\2\end{bmatrix}\tag{3}
$$

The first entry is $(-2)(1) + (1)(0)=-2$. The axis energies are eight and six with zero cross term. The first coordinate retains 8/14 of the energy.

### What does success on reconstruction imply?

Write a centered observation x as the sum of projection Px and orthogonal residual.

$$
\|x\|^2=\|Px\|^2+\|(I-P)x\|^2\tag{4}
$$

Small residuals indicate geometric fidelity, but a target can depend solely on the residual.

## 4. Can colors demonstrate class separation?

They can suggest it. Verify on independent rows using a classifier and a metric chosen in advance.

### Why might PCA axes flip on reruns?

Multiplying a direction and its coordinates by minus one preserves reconstruction. Near-tied eigenvalues can also rotate the subspace.

### Why no other rank-$k$ matrix can do better

Let $P$ project orthogonally onto the row space of any rank-at-most-$k$ competitor $B$. The rows of $X(I-P)$ are perpendicular to those of $XP-B$, so
$$
\|X-B\|_F^2=\|X(I-P)\|_F^2+\|XP-B\|_F^2.
$$
The captured energy $\|XP\|_F^2=\sum_j\sigma_j^2\|Pv_j\|^2$ uses weights in $[0,1]$ with sum at most $\operatorname{tr}(P)\le k$. Moving weight to larger squared singular values can only increase the sum. Thus the first $k$ directions maximize it. Taking $B=XV_kV_k^\top$ attains the bound, and subtracting captured from total energy gives the tail sum.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighborhood size | local scale | fragmentation | local patterns lost |

**Strength.** Low-dimensional views aid inspection.

**Assumptions and limitations.** Distances between t-SNE islands may be misleading.

**Time and space.** Full PCA costs $O(nd\min(n,d))$ work. Dense pairwise methods can use $O(n^2)$ space.

| Method or check | How to use it |
|---|---|
| **PCA** | Maximize linear variance. |
| **Truncated SVD** | Project sparse uncentered counts. |
| **Kernel PCA** | Use eigenvectors of a centered kernel. |
| **MDS** | Approximate pairwise distances. |
| **Isomap** | Use shortest paths on a neighborhood graph. |
| **LLE** | Preserve local linear reconstructions. |
| **t-SNE** | Match probabilistic neighborhoods. |
| **UMAP** | Optimize a low-dimensional neighborhood graph. |

## 6. Experiment

Project synthetic measurements with PCA and verify lost energy from singular values.

<details>
<summary>Worked solution</summary>

Compare squared reconstruction error with the discarded energy at each dimension.

</details>

## 7. Problem set

1. Can colors demonstrate class separation?
2. Why might PCA axes flip on reruns?
3. Project synthetic measurements with PCA and verify lost energy from singular values.

[Open the problem set](../notebooks/15_visual_projection.ipynb) · [Bivariate and Multivariate Analysis](../notes/14_multivariate.md) · [Projection and Feature Selection](../notes/25_reduction_selection.md)

Further reading · [Manifold](https://scikit-learn.org/stable/modules/manifold.html) · [Projection](https://scikit-learn.org/stable/modules/decomposition.html)

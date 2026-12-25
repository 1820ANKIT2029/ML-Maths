# 12.6c · Dimension Reduction for Visualization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/15_visual_projection.md) · [Lecture](../lectures/15_visual_projection.md) · [Notebook](../notebooks/15_visual_projection.ipynb)

### 1. The Big Picture (What & Why)

**What can a two-dimensional map tell us about high-dimensional data?**

A projection trades some relationships for others. PCA preserves as much linear variance as possible. Neighborhood methods emphasize local structure. Check the property a plot preserves before interpreting apparent clusters.

### 2. How It Works (Intuition & Algorithm)

~~~text
Scale with training statistics
      |
      v
Choose global variance or local neighborhood preservation
      |
      v
Project, color by metadata and repeat under perturbations
~~~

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

### 3. Visual / Diagram

![Dimension Reduction for Visualization · The first two axes retain 13 of 14.2 variance units. The discarded direction could still contain important label information.](../diagrams/15_visual_projection.svg)

The first two axes retain 13 of 14.2 variance units. The discarded direction could still contain important label information.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Centered points** by **First axis**. Predict the shape of **Coordinates** and compute its top-left entry.

![Centered points times First axis gives Coordinates](../diagrams/matrix/15_visual_projection.svg)

$$
\begin{bmatrix}-2&1\\0&-2\\2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}-2\\0\\2\end{bmatrix}\tag{3}
$$

The first entry is $(-2)(1) + (1)(0)=-2$. The axis energies are eight and six with zero cross term. The first coordinate retains 8/14 of the energy.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighborhood size | local scale | fragmentation | local patterns lost |

**Strength.** Low-dimensional views aid inspection.

**Assumptions and limitations.** Distances between t-SNE islands may be misleading.

**Time and space.** Full PCA costs $O(nd\min(n,d))$ work. Dense pairwise methods can use $O(n^2)$ space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Project synthetic measurements with PCA and verify lost energy from singular values.

**Sanity check.** Compare squared reconstruction error with the discarded energy at each dimension.

[Open the problem set](../notebooks/15_visual_projection.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can colors demonstrate class separation?**

<details>
<summary>Worked solution</summary>

They can suggest it. Verify on independent rows using a classifier and a metric chosen in advance.

</details>

**Related topics.** [Bivariate and Multivariate Analysis](../notes/14_multivariate.md) · [Projection and Feature Selection](../notes/25_reduction_selection.md)

Further reading · [Manifold](https://scikit-learn.org/stable/modules/manifold.html) · [Projection](https://scikit-learn.org/stable/modules/decomposition.html)

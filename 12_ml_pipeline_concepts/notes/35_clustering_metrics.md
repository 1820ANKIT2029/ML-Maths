# 12.11c · Evaluating Clusters

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/35_clustering_metrics.md) · [Lecture](../lectures/35_clustering_metrics.md) · [Notebook](../notebooks/35_clustering_metrics.ipynb)

### 1. The Big Picture (What & Why)

**How do we evaluate a partition if its cluster names are arbitrary?**

Swapping the names of two groups leaves the partition unchanged. Use pair agreement when external labels exist. Otherwise test geometric separation and stability under perturbations.

### 2. How It Works (Intuition & Algorithm)

~~~text
Fix the features and distance
      |
      v
Build memberships and compare within and across groups
      |
      v
Check stability across seeds and resolutions
~~~

| Method or check | How to use it |
|---|---|
| **Silhouette** | Compare cohesion and separation. |
| **Calinski–Harabasz** | Ratio of between to within dispersion with degrees-of-freedom adjustment. |
| **Davies–Bouldin** | Average worst scatter-to-separation ratios, lower is better. |
| **Rand index** | Fraction of pair decisions that agree. |
| **Adjusted Rand** | Correct pair agreement against a fixed-margin null. |
| **Normalized mutual information** | Normalize shared information by label entropies. |
| **Adjusted mutual information** | Remove expected information under chance. |
| **V-measure** | Harmonic mean of homogeneity and completeness. |
| **Fowlkes–Mallows** | Geometric mean of pair precision and recall. |

### 3. Visual / Diagram

![Evaluating Clusters · Three groups score best under this distance in the illustration. A different scale or geometry may favor another resolution.](../diagrams/35_clustering_metrics.svg)

Three groups score best under this distance in the illustration. A different scale or geometry may favor another resolution.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $U,V$ | n by k and n by h one-hot cluster and reference memberships |
| $N$ | k by h overlap counts |
| $a_i$ | mean distance from i to others in its own group |
| $b_i$ | smallest mean distance from i to any other group |
| $s_i$ | silhouette of point i |

$$
N=U^\top V,\qquad s_i=\frac{b_i-a_i}{\max(a_i,b_i)}\tag{1}
$$

A value near one means neighbors in the same cluster are much closer on average. Use at least two nonempty clusters so a neighboring cluster exists. Set singleton and zero-denominator silhouettes to zero. The usual sample silhouette score requires fewer clusters than observations, and the pair-based Rand formula below requires at least two observations. With reference labels, count pairs together in both partitions by choosing two observations from each overlap cell.

$$
T=\sum_{j,l}\binom{N_{jl}}{2},\qquad \mathrm{FM}=\frac{T}{\sqrt{\left(\sum_j\binom{N_{j+}}2\right)\left(\sum_l\binom{N_{+l}}2\right)}}\tag{2}
$$

The plus index sums a margin. T counts true positive pairs. The two sums count proposed and reference pairs. Fowlkes–Mallows is their pair precision and recall geometric mean when both counts are positive.

#### Worked example

Multiply **Groups transposed** by **Reference**. Predict the shape of **Overlap** and compute its top-left entry.

![Groups transposed times Reference gives Overlap](../diagrams/matrix/35_clustering_metrics.svg)

$$
\begin{bmatrix}1&1&0&0\\0&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1\\0&1\\1&0\\1&0\end{bmatrix}=\begin{bmatrix}0&2\\2&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (1)(0) + (0)(1) + (0)(1)=0$. All mass is off the diagonal, yet both true pairs remain together. The pair score is one.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Cluster count | resolution | merges distinct groups | splits stable groups |

**Strength.** Pair scores ignore label permutations.

**Assumptions and limitations.** Silhouette favors compact groups in the chosen metric.

**Time and space.** Exact Euclidean silhouette for d features costs $O(n^2d)$ time and $O(n^2)$ space with a full distance matrix. Chunking reduces memory.

### 6. Practical Checks & Companion Notebook

**Experiment.** Sweep cluster count and compare silhouette with adjusted Rand agreement on synthetic groups.

**Sanity check.** Verify that permuting cluster IDs leaves adjusted Rand unchanged.

[Open the problem set](../notebooks/35_clustering_metrics.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a high silhouette prove that groups have meaning?**

<details>
<summary>Worked solution</summary>

No. A nuisance feature measured on a large scale could drive the separation.

</details>

**Related topics.** [Dimension Reduction for Visualization](../notes/15_visual_projection.md) · [Fair Comparisons Between Pipelines](../notes/40_model_comparison.md)

Further reading · [Clustering](https://scikit-learn.org/stable/modules/clustering.html) · [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

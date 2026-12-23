# 04.1.b.i · Hierarchical Clustering (Agglomerative, Divisive)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/06_hierarchical_clustering.ipynb)

## 1. When should two populations merge?

Two dense towns are joined by a string of houses. A single close pair can join the towns even if most residents live far from the other center.

Hierarchical clustering organizes groups into a nested tree.

```text
             {0,2,6}
             /     \       down: split
          {0,2}    {6}     up:   merge
          /   \
        {0}   {2}
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $A,B$ | Groups with sizes $a,b$ and means $\mu_A,\mu_B$ |
| $Z$ | Membership matrix at one cut |
| $C$ | Group centers |
| $W$ | Within-group sum of squares |

$$
W(A)=\sum_{i\in A}\|x_i-\mu_A\|^2\qquad\tag{1}
$$

For a set $A$, $\mu_A$ is its mean and $W(A)$ measures its internal dispersion. The factor $ab/(a+b)$ penalizes merging two large groups more strongly than merging two small groups at the same centroid separation.

$$
\Delta=W(A\cup B)-W(A)-W(B)=\frac{ab}{a+b}\|\mu_A-\mu_B\|^2\qquad\tag{2}
$$

At each cut $W=\|X-ZC\|_F^2$. Expand each distance around its old group mean. Cross terms sum to zero. The added cost is $a\|\mu_A-\mu\|^2+b\|\mu_B-\mu\|^2$, where $\mu=(a\mu_A+b\mu_B)/(a+b)$. Substitution yields Ward's merge cost. Greedy Ward minimizes that increase. A divisive alternative bisects a high-error node by two-means.

## 3. Why cluster size matters to Ward's rule

Let two groups of sizes $a,b$ have means $u,v$. Their pooled mean $w=(au+bv)/(a+b)$ moves the first center by $b(v-u)/(a+b)$. Within each group deviations from its own mean sum to zero. Expanding the new squared distances therefore adds

$$
\Delta=a\|u-w\|^2+b\|v-w\|^2=\frac{ab}{a+b}\|u-v\|^2.\qquad\tag{3}
$$

With equal sizes of 100 a gap of 1 costs 50. Merging two singletons separated by 3 costs only 4.5. Single linkage compares nearest pairs and has no corresponding penalty for population size.

## 4. A worked example

![Average rows multiplied by Inputs gives Two means.](../diagrams/06_hierarchical_clustering.svg)

Find entry $(2,1)$ of **Two means**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1/2&1/2&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\2\\6\end{bmatrix}=\begin{bmatrix}1\\6\end{bmatrix}\qquad\tag{4}
$$

The first group has mean 1 and error 2. Merging with 6 adds $(2/3)(1-6)^2=50/3$. A top-down search can propose the same partition but is free to choose another.

## 5. Algorithm and assumptions

1. Begin with leaves or one root.
2. Merge nearest groups or split a chosen group.
3. Cut the tree at a chosen depth.

**When to use it.** Multiscale exploration of small datasets. Ward assumes Euclidean coordinates.

**A point to watch.** Dendrogram heights depend on linkage conventions.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Compare partitions at equal group counts from both directions.

**Question for the experiment.** When the divisive and agglomerative fits disagree, what irreversible early choice might explain the different partitions?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Cut size | Leaf groups retained | Hides detail | Fragments groups |
| Minimum split size | Divisive stopping | Over-splitting | Stops prematurely |

**Strengths (Pros):**

- Nested explanation
- Several cuts per fit

**Weaknesses (Cons):**

- Early decisions persist
- Large distance tables

**Time & Space Complexity:** Optimized Ward uses $O(n^2d)$ distance setup and $O(n^2)$ time and space for merging. Balanced bisection with $T$ passes per split costs about $O(Tnd\log k)$. A new joint hierarchy requires refitting.

</details>

## 7. Problems

1. When does merging two groups add zero squared error?
2. Derive the increase in squared error from pooling two groups and give a case where the smaller center gap costs more.
3. Compute the increase directly from residuals for two nonconstant groups. Check the formula using just their means and sizes.

<details>
<summary>Solution to problem 1</summary>

For nonempty groups the prefactor is positive, so the increase vanishes exactly when their means agree.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/06_hierarchical_clustering.ipynb) · [Mini-batch K-Means](05_mini_batch_k_means.md) · [BIRCH](07_birch.md)

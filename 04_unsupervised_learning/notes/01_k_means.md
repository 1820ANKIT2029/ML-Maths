# 04.1.a.i · K-Means Clustering

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/01_k_means.ipynb) · [Next lecture in the core sequence](35_gaussian_mixture.md)

## 1. What makes the average the right center?

Suppose four couriers finish their shifts at positions 1, 3, 7 and 9 along a road. We can park two vans anywhere. A courier walks to the nearer van. If we care especially about long walks, we might pay the square of each walking distance. Where should we park?

K-means represents each group by its average point.

```text
1   3        7   9
  ^            ^
mean 2       mean 8      cut at 5
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $k$ | Group count |
| $C$ | Center matrix of shape $k\times d$, row $c_j^\top$ |
| $Z$ | One-hot assignment matrix, $n\times k$ |
| $n_j$ | Number assigned to group $j$ |

$$
z_i=\arg\min_j\|x_i-c_j\|_2^2\qquad\tag{1}
$$

Read $z_i$ as the index of the nearest center. Row $i$ of $Z$ has a single 1 in column $z_i$, so row $i$ of $ZC$ is exactly the assigned center. The squared Frobenius norm adds one squared error for each coordinate of each row.

$$
J=\sum_i\|x_i-c_{z_i}\|^2=\|X-ZC\|_F^2\qquad\tag{2}
$$

For fixed assignments the derivative with respect to $c_j$ is $2n_jc_j-2\sum_{i:z_i=j}x_i$. Setting it to zero gives the mean. In matrix form $Z^\top ZC=Z^\top X$. The left factor is diagonal with counts. For nonempty groups, $C=\operatorname{diag}(n_1,\ldots,n_k)^{-1}Z^\top X$. Reassigning each row also minimizes its own term, so neither step raises $J$. Restart empty centers carefully.

## 3. A descent argument and what it does not prove

Suppose for a moment that we know which couriers will use one van. Call this group $G$, its size $m$ and its mean $\bar x$. For a proposed parking point $u$, insert and subtract $\bar x$ inside every distance. This gives

$$
\sum_{i\in G}\|x_i-u\|^2=\sum_{i\in G}\|x_i-\bar x\|^2+2(\bar x-u)^\top\sum_{i\in G}(x_i-\bar x)+m\|\bar x-u\|^2.\qquad\tag{3}
$$

The middle sum is zero by the definition of the mean. Thus moving a van a distance $a$ from the group mean increases the cost by exactly $ma^2$ if the assignments are fixed. This also proves uniqueness for a nonempty group without using a derivative.

Now release the assignments. Write $Z_t,C_t$ for the assignment matrix and centers at iteration $t$. The two minimizations give

$$
J(Z_{t+1},C_{t+1})\le J(Z_{t+1},C_t)\le J(Z_t,C_t).\qquad\tag{4}
$$

The right inequality holds row by row. The left one holds group by group. Since squared distances are nonnegative, the costs converge. With deterministic ties and nonempty clusters there are finitely many partitions, and each strict improvement rules out the previous partition. No step compares our answer with every possible partition.

For a counterexample, place three points at 0, 4 and 10. Starting with centers 0 and 5 gives groups $\{0\},\{4,10\}$. Their means 0 and 7 induce the same groups and cost 18. Centers 2 and 10 instead give cost 8. Both satisfy the update equations. This is the reason to compare several initializations.

## 4. A worked example

![Assignments Z^T multiplied by Inputs X gives Group sums.](../diagrams/01_k_means.svg)

Find entry $(2,1)$ of **Group sums**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&0&0\\0&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\3\\7\\9\end{bmatrix}=\begin{bmatrix}4\\16\end{bmatrix}\qquad\tag{5}
$$

Each diagonal count is 2. Divide the sums 4 and 16 by 2 to get centers 2 and 8. The four squared errors are all 1, so $J=4$.

## 5. Algorithm and assumptions

1. Choose k starting centers.
2. Assign each row to its closest center.
3. Average each group and repeat until stable.

**When to use it.** Compact numeric clusters such as customer usage profiles. Distances reflect similarity and cluster spreads are comparable.

**A point to watch.** Inertia alone favors ever larger $k$.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Compare inertia per row and silhouette as $k$ changes.

**Question for the experiment.** Use the same samples at each cluster count. Can the smallest training error and the most reproducible partition select different counts? Explain why the costs themselves cannot select the number of vans.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| k | Groups | Merges modes | Fragments groups |
| Restarts | Initializations | Poor local fit | Extra computation |

**Strengths (Pros):**

- Fast updates
- Simple prototypes

**Weaknesses (Cons):**

- Sensitive to extremes
- Favors round groups

**Time & Space Complexity:** $T$ iterations take $O(Tnkd)$ time and $O(nk+kd)$ working space with stored distances. A new point costs $O(kd)$.

</details>

## 7. Problems

1. Why can a second run find a lower cost even after convergence?
2. Derive the two minimization steps. Then use the three-point counterexample to show why convergence alone cannot certify the best partition.
3. Implement both updates without a clustering library. Track the objective after every full pass and check that it cannot increase. Compare two initializations.

<details>
<summary>Solution to problem 1</summary>

Assignments make the joint problem nonconvex. A different start can reach a different stable partition.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/01_k_means.ipynb) · [Gaussian Mixture Density](35_gaussian_mixture.md) · [K-Medians](03_k_medians.md)

Further reading · [Stanford CS229 — K-Means Clustering](https://cs229.stanford.edu/notes_archive/cs229-notes7a.pdf)

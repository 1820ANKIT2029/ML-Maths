# 04.1.a.ii · K-Medoids (PAM)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/02_k_medoids.ipynb)

## 1. Where should a depot go if only existing shops are eligible?

A delivery service knows travel times between shops. Averaging their addresses might put a depot in a river. Even an address on land may be unreachable in the road network.

PAM represents every group by an actual observation called a medoid.

```text
shops       0 ------- 2 ---------------- 7
total cost  9         7                  12
                      ^ selected shop
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $D$ | Symmetric $n\times n$ dissimilarities with zeros on the diagonal |
| $M$ | Set of $k$ selected row indices |
| $S$ | Selection matrix with one unit column per medoid, $n\times k$ |
| $a_i$ | Distance to the closest medoid |

$$
a_i=\min_{j\in M}D_{ij}\qquad\tag{1}
$$

The columns of $S$ are standard basis vectors $e_j$ for $j\in M$. Thus $(DS)_{ia}$ is the distance from row $i$ to the $a$th selected object. Choose the smallest entry in each row, then add those minima. A valid center must have a training index.

$$
J(M)=\sum_i a_i=\sum_i\min_j(DS)_{ij}\qquad\tag{2}
$$

The product $DS$ copies the selected columns. For a proposed replacement $u\to v$, let $b_i$ be the nearest distance after excluding $u$. With a single medoid, the remaining set is empty, so set $b_i=+\infty$. The change is $\sum_i[\min(b_i,D_{iv})-a_i]$. PAM examines the swap neighborhood and accepts a negative minimum. A local optimum need not be global.

## 3. A median on a line

Suppose $m$ shops lie at sorted positions $u_1,\ldots,u_m$. Write $F(v)=\sum_i |v-u_i|$. Moving from shop $j$ to the next adds the gap to each of the first $j$ trips and saves the gap on each remaining trip. Hence

$$
F(u_{j+1})-F(u_j)=(2j-m)(u_{j+1}-u_j).\qquad\tag{3}
$$

Before the middle the cost cannot rise. After the middle it cannot fall. For even $m$ the central pair ties. On a road network the ordering argument disappears, but the distance column sums still give the costs.

## 4. A worked example

![Distances D multiplied by Select row 2 gives Distances.](../diagrams/02_k_medoids.svg)

Find entry $(3,1)$ of **Distances**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}0&2&7\\2&0&5\\7&5&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\0\end{bmatrix}=\begin{bmatrix}2\\0\\5\end{bmatrix}\qquad\tag{4}
$$

With one medoid, column sums are 9, 7 and 12. The middle point wins with cost 7. No arithmetic average of the objects was required.

## 5. Algorithm and assumptions

1. Compute pairwise distances.
2. Try swapping a medoid with an unselected row.
3. Keep the best improving swap until none exists.

**When to use it.** Small distance tables for routes or documents. The dissimilarity ranks comparable cases sensibly.

**A point to watch.** PAM minimizes unsquared dissimilarities here.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Compare total distance and check that every representative occurs in the data.

**Question for the experiment.** Does adding another depot improve agreement across samples as much as it improves travel cost?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| k | Medoids | Coarse groups | Tiny groups |
| Swap passes | Search budget | Early stop | Wasted search budget |

**Strengths (Pros):**

- Actual representatives
- Flexible distances

**Weaknesses (Cons):**

- Quadratic storage
- Local optima

**Time & Space Complexity:** Construct Euclidean $D$ in $O(n^2d)$ time and $O(n^2)$ space. Cached nearest alternatives allow $O(k(n-k)n)$ per swap pass. Query cost is $k$ distance evaluations.

</details>

## 7. Problems

1. If the distance from shop 2 to shop 3 increases by one, does shop 2 still win?
2. Show how the change in total travel distance identifies both optimal shops for four distinct positions on a line.
3. Compute all costs for shops at 0, 2, 5 and 11. Verify the adjacent differences without summing the distances a second time.

<details>
<summary>Solution to problem 1</summary>

Yes. Its cost rises to 8. The other costs become 9 and 13.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/02_k_medoids.ipynb) · [K-Means Clustering](01_k_means.md) · [K-Medians](03_k_medians.md)

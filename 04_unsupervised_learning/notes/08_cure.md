# 04.1.b.iii · CURE

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/08_cure.ipynb)

## 1. Can shrinking representatives change the next merge?

A long market has an outlying stall beside a second market. Most of its stalls lie near a third. Which neighbor appears closest depends on how far the representative stalls move inward.

CURE describes each cluster with several points pulled toward its center.

```text
0 ---> 1          4          7 <--- 8       10
end    anchor     mean       anchor  end      next group
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $R_A$ | Selected rows for cluster $A$, at most $c\times d$ |
| $\mu_A$ | Cluster mean vector |
| $\alpha$ | Fraction moved toward the mean |
| $U_A$ | Shrunken representatives |

$$
u=(1-\alpha)r+\alpha\mu_A\qquad\tag{1}
$$

Each row $r^\top$ of $R_A$ represents one original observation. Its updated position $u$ lies on the line segment joining it to $\mu_A$. At $\alpha=0$ the position is unchanged. At $\alpha=1$ every representative lands at the center.

$$
d(A,B)=\min_{u\in U_A,v\in U_B}\|u-v\|_2\qquad\tag{2}
$$

Take a point far from the mean, then repeatedly maximize the distance to the nearest selected point. Stack the shifts as $U_A=(1-\alpha)R_A+\alpha\mathbf1\mu_A^\top$. Subtracting the mean leaves $(1-\alpha)(r-\mu_A)$, so spread contracts predictably. Choose the smallest inter-set distance as the next greedy merge.

## 3. A change in merge order

Group A has observations $-2,-2,4$, mean zero and representatives $-2,4$. B and C are singletons at $5,-4.5$. Moving both representatives a fraction $\alpha$ toward zero moves the right one twice as fast. The nearest distances become

$$
d(A,B)=1+4\alpha,\qquad d(A,C)=2.5+2\alpha.\qquad\tag{3}
$$

The distances tie at $\alpha=0.75$. B wins below this point and C above it. B and C stay 9.5 units apart. A's right end initially favors B, but its center lies closer to C.

## 4. A worked example

![Shrink weights multiplied by Ends and mean gives Representatives.](../diagrams/08_cure.svg)

Find entry $(2,1)$ of **Representatives**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}3/4&0&1/4\\0&3/4&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\8\\4\end{bmatrix}=\begin{bmatrix}1\\7\end{bmatrix}\qquad\tag{4}
$$

With endpoints 0 and 8 and mean 4, shrinking by a quarter gives 1 and 7. A singleton at 10 is now distance 3 from the nearest representative instead of 2.

## 5. Algorithm and assumptions

1. Select widely spaced points per cluster.
2. Shrink them toward the mean.
3. Merge the closest representative sets and recompute.

**When to use it.** Irregular groups in modest Euclidean datasets. Distances and sampled boundary points represent the population.

**A point to watch.** Shrinking to the mean completely destroys the intended shape information.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Vary shrinkage and inspect which bridge merges first.

**Question for the experiment.** At which shrinkage setting do the assignments appear most reproducible? Which parts of the sample lose influence first?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Representatives | Shape detail | Loses geometry | More comparisons |
| Shrinkage | Pull inward | Outliers dominate | Becomes centroid-like |

**Strengths (Pros):**

- Several shape anchors
- Adjustable shrinkage

**Weaknesses (Cons):**

- Repeated distance searches
- Sampling can miss small groups

**Time & Space Complexity:** A direct all-pairs rescan across merges costs up to $O(n^3c^2d)$ time with $O(n^2+ncd)$ storage. Nearest-representative assignment costs $O(kcd)$.

</details>

## 7. Problems

1. How does the distance between two representatives in the same group change?
2. Construct three groups where a change in shrinkage reverses the nearest pair.
3. Find the distances from A to both neighbors at shrinkage 0, 0.75 and 1 for the final construction.

<details>
<summary>Solution to problem 1</summary>

Both move toward the same mean. Their difference is multiplied by $1-\alpha$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/08_cure.ipynb) · [BIRCH](07_birch.md) · [DBSCAN](09_dbscan.md)

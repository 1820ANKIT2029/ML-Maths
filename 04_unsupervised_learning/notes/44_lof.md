# 04.6.c · Local Outlier Factor (LOF)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/44_lof.ipynb)

## 1. What keeps duplicate neighbors from dominating a local comparison?

A sensor rounds readings to one decimal place. Several nearby records may look nearly identical, making ordinary reciprocal distances enormous.

LOF compares a point's local density with the densities around its neighbors.

```text
neighbor densities [4,6] -> average 5
query density 1          -> ratio 5 -> locally sparse
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $N_i$ | Neighbor set excluding self during fitting |
| $r_j$ | Distance from $j$ to its kth neighbor |
| $D$ | Distance matrix |
| $l_i$ | Local reachability density |
| $A$ | Row-normalized neighbor mask |

$$
R_{ij}=\max(D_{ij},r_j),\qquad l_i=\frac{|N_i|}{\sum_{j\in N_i}R_{ij}}\qquad\tag{1}
$$

Each nonzero entry of $A$ equals $1/|N_i|$ for one neighbor of query $i$. The comparison uses the reference neighbor's distance scale $r_j$. For new queries the numerator uses reference densities and the denominator uses the new query's own density.

$$
\operatorname{LOF}=(A l)\oslash l\qquad\tag{2}
$$

This is a scoring rule. Replacing a very short distance by the neighbor's radius limits density spikes. Entrywise division $\oslash$ compares the mean density in the neighborhood with the point's own density. Values near one indicate similar density. For $q$ new queries, freeze the reference radii and densities. Use a $q\times n$ weight matrix $A_*$ and compute $(A_*l_{\rm ref})\oslash l_*$ with a separate length-$q$ query density vector $l_*$. Here ties are broken to keep exactly $k$ neighbors. If ties are included instead, use the actual neighbor count in each mean. Duplicate rows can give a zero denominator.

## 3. A bound from the neighbors' radii

For query $x$ let $N$ be its $k$ reference neighbors and $r_j$ their reference core radii. Each reachability distance is at least $r_j$. With a positive sum of radii,

$$
l(x)=\frac{k}{\sum_{j\in N}\max(d(x,j),r_j)}\le\frac{k}{\sum_{j\in N}r_j}.\qquad\tag{3}
$$

Equality holds if $x$ lies within every corresponding radius. While the neighbor set stays fixed, movements inside this common region leave the density and the ratio score unchanged. All-zero radii and distances still require numerical handling.

## 4. A worked example

![Neighbor weights multiplied by Densities gives Local averages.](../diagrams/44_lof.svg)

Find entry $(1,1)$ of **Local averages**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1/2&1/2&0\\0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\6\\2\end{bmatrix}=\begin{bmatrix}5\\4\end{bmatrix}\qquad\tag{4}
$$

For query densities 1 and 4, the first mean 5 gives LOF 5. The second mean 4 gives LOF 1. The first point is much sparser than its neighbors.

## 5. Algorithm and assumptions

1. Find k nearest reference neighbors.
2. Estimate reachability-adjusted local densities.
3. Compare neighboring densities to each query density.

**When to use it.** Local anomalies in populations with varying density. Distances are meaningful and neighborhoods have nonzero radii.

**A point to watch.** Novelty mode is for new rows. Training scores use a different neighbor convention.

## 6. Experimental design

**Preprocessing Required:** Keep numeric units consistent. Fit any standardization only on the reference sample.

**Evaluation design:** Fit the score on reference observations, then set the alarm threshold using separate calibration rows. Measure false alarms and detection on a third sample. Larger lab scores indicate greater abnormality.

**Sanity Check:** Compare anomaly ranks across several k values.

**Question for the experiment.** Does increasing the neighbor count cause a small group to be compared with another population? Examine recall and false alarms.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbors | Density scale | Noisy ratios | Hides local effects |
| Alarm quantile | Threshold | Many flags | Misses events |

**Strengths (Pros):**

- Local comparison
- Handles uneven density

**Weaknesses (Cons):**

- Distance concentration
- Duplicate sensitivity

**Time & Space Complexity:** Brute fitting costs $O(n^2d)$ time with $O(nk)$ stored neighbors plus distance workspace. One direct query costs $O(nd+n)$ with partial selection.

</details>

## 7. Problems

1. Can uniformly scaling all distances change the density ratios?
2. Prove the upper bound and give conditions under which moving a query leaves its score unchanged.
3. Use two fixed reference radii and compare two interior queries and a third beyond one radius.

<details>
<summary>Solution to problem 1</summary>

With unchanged neighbor identities, densities scale inversely and the common factor cancels.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/44_lof.ipynb) · [One-Class SVM](43_one_class_svm.md) · [Elliptic Envelope](45_elliptic_envelope.md)

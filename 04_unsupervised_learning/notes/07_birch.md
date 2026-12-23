# 04.1.b.ii · BIRCH

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/07_birch.ipynb)

## 1. Can a compact summary hide an isolated point?

A streaming system absorbs new records whenever the resulting root mean square radius stays small. Can we assume that all records are near the center?

BIRCH summarizes nearby points in a compact tree before global clustering.

```text
{1,3} -> [2,4,10] --+
{5}   -> [1,5,25] --+-> [3,9,35] -> radius 1.63
                        N L S
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $N$ | Summary count |
| $L$ | Feature sum $X^\top\mathbf1_n$ for the summarized rows |
| $S$ | Sum of squared lengths $\operatorname{tr}(X^\top X)$ |
| $R$ | Root mean squared distance to the center |

$$
\mu=L/N,\qquad R^2=S/N-\|\mu\|^2\qquad\tag{1}
$$

All three summary fields refer to the same set of rows, so $n=N$ for that entry. The trace $\operatorname{tr}(X^\top X)$ adds the squared length of every row. The average squared radius is a second moment minus the squared mean.

$$
\sum_i\|x_i-\mu\|^2=S-\|L\|^2/N\qquad\tag{2}
$$

Expand the squares to obtain $S-2\mu^\top L+N\mu^\top\mu$ and substitute the mean. A clustering feature is the triple $(N,L,S)$. Merging disjoint entries adds each field. A radius threshold controls absorption locally, with no guarantee of globally minimizing the final error.

## 3. Average radius versus maximum deviation

Put $m-1$ records at zero and one at $L>0$. The mean is $L/m$. Subtract the squared mean from the mean square to obtain the radius $r$.

$$
r^2=\frac{L^2}{m}-\frac{L^2}{m^2},\qquad \frac{\max_i |x_i-L/m|}{r}=\sqrt{m-1},\quad m\ge2.\qquad\tag{3}
$$

For 101 records the furthest deviation is ten times the radius. A large summary can absorb a distant point even if its previous radius was zero.

## 4. A worked example

![Combine rows multiplied by Count sum squares gives Merged summary.](../diagrams/07_birch.svg)

Find entry $(1,3)$ of **Merged summary**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&4&10\\1&5&25\end{bmatrix}=\begin{bmatrix}3&9&35\end{bmatrix}\qquad\tag{4}
$$

The data 1, 3 and 5 give $(3,9,35)$. Thus $\mu=3$ and $R=\sqrt{35/3-9}=\sqrt{8/3}$. Radius 1 would reject that merge.

## 5. Algorithm and assumptions

1. Descend to the closest leaf entry.
2. Absorb a row if the radius stays small.
3. Split overflowing nodes and cluster leaf summaries.

**When to use it.** Large streams of roughly spherical groups. Local squared distances are meaningful.

**A point to watch.** A radius bound is an average, not a bound on every individual distance.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Compare leaf count and final assignments after shuffling rows.

**Question for the experiment.** As the radius threshold rises, how much detail survives in the leaf summaries and how stable are the resulting partitions?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Threshold | Local radius | Too many entries | Erases structure |
| Branch factor | Children per node | Tall tree | Costly scans |

**Strengths (Pros):**

- Compact summaries
- Incremental fit

**Weaknesses (Cons):**

- Order sensitivity
- Spherical bias

**Time & Space Complexity:** For tree height $h$, branching $b$ and $s$ stored entries, insertion costs $O(hbd)$ and storage $O(sd)$. A full nearest-leaf scan is $O(sd)$ per query. Final clustering costs extra.

</details>

## 7. Problems

1. Does doubling every coordinate double the stored squared sum?
2. Show that a bound on root mean square radius gives no uniform bound on the maximum deviation independent of group size.
3. Check the ratio for one observation at 10 and a hundred at zero. Would a radius threshold of 1 admit the last point?

<details>
<summary>Solution to problem 1</summary>

It multiplies $S$ by four and $L$ by two. The radius doubles.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/07_birch.ipynb) · [Hierarchical Clustering (Agglomerative, Divisive)](06_hierarchical_clustering.md) · [CURE](08_cure.md)

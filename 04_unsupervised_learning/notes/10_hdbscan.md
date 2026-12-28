# 04.1.c.ii · HDBSCAN

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/10_hdbscan.ipynb)

## 1. Which connections survive a density requirement?

A narrow bridge joins two busy stations. Physical proximity makes the bridge look short. The small number of passengers around each bridge stop suggests treating it as weak.

HDBSCAN selects persistent clusters from a hierarchy of density scales.

```text
lambda = 1       C begins
lambda = 2       C splits into two children of size 4
                 8 lifetimes of 1 each, total 8
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $c_i$ | Distance to the $m$th neighbor including self here |
| $D,M$ | Original and mutual reachability matrices $n\times n$ |
| $\lambda$ | Inverse edge distance |
| $C$ | Candidate cluster with birth scale $\lambda_b$ |

$$
M_{ij}=\max(c_i,c_j,D_{ij})\quad(i\ne j)\qquad\tag{1}
$$

The core count is $m$. Raising every edge to at least both endpoint core distances suppresses narrow bridges of isolated points. Large $\lambda=1/M_{ij}$ corresponds to a small connection radius. The cluster birth and departure scales must use this same convention.

$$
S(C)=\sum_{i\in C}(\lambda_i-\lambda_b)\qquad\tag{2}
$$

A sparse endpoint raises an edge cost even if the two points are close. Removing long edges of the minimum spanning tree reproduces threshold connectivity. Condense branches smaller than the minimum size. A point leaving at $\lambda_i$ contributes its lifetime. Stack a branch's lifetimes into $v$ and compute $\mathbf1^\top v$. Excess-of-mass selection compares that stability with the total chosen descendant stability.

## 3. Recovering a core graph by a cut

Let $c_i$ be the radius required to include the chosen minimum number of neighbors at $i$, with a consistent convention for counting the point itself. Let $d_{ij}$ be the original distance. At radius $r$,

$$
\max\{c_i,c_j,d_{ij}\}\le r\iff c_i\le r,\ c_j\le r,\ d_{ij}\le r.\qquad\tag{3}
$$

Thus thresholding mutual reachability retains exactly the edges joining nearby core points. A minimum spanning tree preserves connectivity at every threshold. Otherwise a missing connection of weight at most $r$ could replace a heavier edge on its tree path, contradicting minimality. Selecting stable branches requires a further step.

## 4. A worked example

![Sum lifetimes multiplied by Lifetimes gives Stability.](../diagrams/10_hdbscan.svg)

Find entry $(1,1)$ of **Stability**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\2\\4\end{bmatrix}=\begin{bmatrix}8\end{bmatrix}\qquad\tag{4}
$$

Suppose an eligible branch of eight points begins at $\lambda=1$ and splits into two groups of four at $\lambda=2$. Each point contributes one to the parent. The displayed entries aggregate these lifetimes in blocks of two, two and four points, for a total of 8. With minimum cluster size two, both children qualify. If the four points of one child leave at 3 and those of the other at 3.25, their stabilities are $4(3-2)=4$ and $4(3.25-2)=5$. Their combined stability 9 exceeds the parent's 8.

## 5. Algorithm and assumptions

1. Compute core and mutual reachability distances.
2. Build a minimum spanning tree and condense small branches.
3. Select persistent nonoverlapping branches.

**When to use it.** Variable-density spatial data with noise. Groups persist over a range of density scales.

**A point to watch.** A membership strength is not a calibrated class probability.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Compare cluster count, noise share and membership strength across sizes.

**Question for the experiment.** Which small branches disappear as minimum cluster size increases? How does this change the fraction assigned to a cluster?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum size | Smallest branch | Many tiny clusters | Drops small groups |
| Minimum samples | Core smoothing | Noisy links | More noise |

**Strengths (Pros):**

- Multiple scales
- Noise handling

**Weaknesses (Cons):**

- Parameter-sensitive hierarchy
- Harder to explain

**Time & Space Complexity:** Dense distances and Prim construction cost $O(n^2d)$ time and $O(n^2)$ memory, plus $O(n\log n)$ edge sorting. A joint refit has the same cost.

</details>

## 7. Problems

1. Why can a long sparse bridge disappear before either dense group?
2. Prove the threshold equivalence and justify why one spanning tree suffices for all cuts.
3. Build three mutual reachability distances with core radii 1, 1 and 3. Check which edges remain at radius 2.

<details>
<summary>Solution to problem 1</summary>

A bridge endpoint with a large core distance forces a large mutual-reachability value even on a short link.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/10_hdbscan.ipynb) · [DBSCAN](09_dbscan.md) · [OPTICS](11_optics.md)

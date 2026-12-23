# 04.1.c.i · DBSCAN

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/09_dbscan.ipynb)

## 1. Can a point belong to two density neighborhoods?

Two groups of homes share a mailbox. The mailbox has few neighbors of its own, yet a resident of either group can reach it in one short step.

DBSCAN grows groups from dense neighborhoods and leaves isolated rows unassigned.

```text
0 ------ 1 ------ 2                    6
border   core     border               noise
radius 1, at least 3 points counting self
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $D$ | Pairwise distances $n\times n$ |
| $A$ | Binary neighborhood matrix including the diagonal |
| $m$ | Minimum count including self |
| $s$ | Counts of shape $n\times1$ |

$$
A_{ij}=\mathbf1[D_{ij}\le\epsilon],\qquad s=A\mathbf1_n\qquad\tag{1}
$$

Here $\epsilon$ is a distance in the input units. The indicator $\mathbf1[E]$ equals 1 when condition $E$ holds. Row $i$ of $A$ identifies all observations inside the ball centered on row $i$, including $i$ itself.

$$
\text{core}(i)\iff s_i\ge m\qquad\tag{2}
$$

There is no fitted loss. Set $P=\operatorname{diag}(\mathbf1[s\ge m])$. The nonzero core block of $PAP$ represents links between core points. Its connected components define groups. A noncore row may join a touching component but cannot propagate a connection between two components.

## 3. Why a border assignment can depend on order

Take positions $-1.8,-1.7,-1.6,-1,0,1,1.6,1.7,1.8$. Use a closed radius of 1 and require four neighbors including the point itself. The origin sees only $-1,0,1$, so it cannot expand a cluster. Both endpoints at $-1$ and $1$ are core points.

The graph restricted to core points has two connected components. The origin touches both, but a path through it cannot connect them by core expansion. An implementation assigning each border point to the first reaching group can change its answer under a permutation while preserving both core components.

## 4. A worked example

![Radius graph multiplied by Ones gives Local counts.](../diagrams/09_dbscan.svg)

Find entry $(2,1)$ of **Local counts**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&0&0\\1&1&1&0\\0&1&1&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\\1\end{bmatrix}=\begin{bmatrix}2\\3\\2\\1\end{bmatrix}\qquad\tag{3}
$$

For positions 0, 1, 2 and 6 with radius 1 and $m=3$, only point 1 is core. Points 0 and 2 are border points. Point 6 is noise.

## 5. Algorithm and assumptions

1. Count neighbors within epsilon.
2. Connect core points to nearby core points.
3. Attach border points and mark the rest as noise.

**When to use it.** Spatial clusters with similar density and occasional noise. One density scale separates most groups.

**A point to watch.** Counting border rows as bridges can incorrectly join clusters.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Inspect noise fraction alongside a plot of assignments.

**Question for the experiment.** Does changing the radius improve agreement by joining the two moons? Check group count and noise alongside stability.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| epsilon | Radius | Mostly noise | Merges groups |
| Minimum count | Density requirement | Spurious groups | Loses thin bands |

**Strengths (Pros):**

- Nonconvex groups
- Explicit noise

**Weaknesses (Cons):**

- Sensitive to units
- One global radius

**Time & Space Complexity:** Brute force costs $O(n^2d)$ time and up to $O(n^2)$ memory. A frozen core-distance check costs $O(nd)$ per query but cannot update connectivity.

</details>

## 7. Problems

1. If the radius stays 1 and the minimum count becomes 2, what changes?
2. Find a shared border point and explain why the two adjacent groups remain distinct.
3. Build the radius graph directly. Count the core neighbors of the origin and check that no edge joins a negative core to a positive core.

<details>
<summary>Solution to problem 1</summary>

The two border points become core. The isolated point still has only itself.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/09_dbscan.ipynb) · [CURE](08_cure.md) · [HDBSCAN](10_hdbscan.md)

# 04.1.c.iii · OPTICS

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/11_optics.ipynb)

## 1. How do we read a valley in a reachability plot?

Imagine walking through a city, always visiting the next most accessible address from the explored region. Entering a new suburb can be expensive even if travel inside it is cheap.

OPTICS orders rows so dense regions appear as valleys of reachability distance.

```text
reachability
5  *
4  |       *
1  +---*---+   -> visit order
   A   C   B
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $D$ | Distance matrix $n\times n$ |
| $c_i$ | Core distance for minimum count $m$, infinite if unsupported |
| $R_{ij}$ | Directed reachability from core $i$ to neighbor $j$ |
| $r_j$ | Best pending reachability |

$$
R_{ij}=\max(c_i,D_{ij})\qquad\tag{1}
$$

The update only considers eligible unvisited neighbors of a core point $i$. Read the arrow as replacing the old value of $r_j$ by the smaller of two distances. The asymmetry comes from using $c_i$ rather than $c_j$.

$$
r_j\leftarrow\min(r_j,R_{ij})\qquad\tag{2}
$$

For explored cores $E$, take column minima of $R_{E,:}$ over eligible edges to unvisited rows. A closer edge cannot beat its source's core distance. Selecting the smallest pending value gives the next row. Restart with infinite reachability when the queue empties. A permutation matrix $P$ reorders recorded values into the plot $Pr$. This is a traversal rule.

## 3. Reading a horizontal cut

Let $r_i$ and $c_i$ be reachability and core distance in traversal order. For a horizontal cut $e$ within the search radius, $r_i>e$ means the current point cannot continue the preceding dense run. If also $c_i\le e$, it can seed a new run. If $r_i>e$ and $c_i>e$, mark it as noise for this extraction. A row with $r_i\le e$ joins the current run since a previously explored core reached it within the cut.

For $r=(\infty,1,2,6,1)$ and $c=(1,1,2,1,1)$ the cut at 2 starts runs at positions 1 and 4. At 6 there is one run. A steepness criterion instead detects relative changes, so one horizontal cut need not reproduce it.

## 4. A worked example

![Visit 1 3 2 multiplied by Distances gives Visit profile.](../diagrams/11_optics.svg)

Find entry $(1,1)$ of **Visit profile**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&0&0\\0&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}5\\4\\1\end{bmatrix}=\begin{bmatrix}5\\1\\4\end{bmatrix}\qquad\tag{3}
$$

A finite segment with recorded values 5, 4 and 1 in row order becomes 5, 1 and 4 in visit order. The middle dip is a candidate dense region. Confirm its extent over several points.

## 5. Algorithm and assumptions

1. Compute core distances.
2. Update candidate reachability from each visited core.
3. Visit the lowest pending value and inspect the ordered profile.

**When to use it.** Exploratory analysis when a density cutoff is unknown. Neighborhoods carry stable density information.

**A point to watch.** Reachability is directed. HDBSCAN uses a symmetric edge weight instead.

## 6. Experimental design

**Preprocessing Required:** Choose comparable units before computing distances. Impute missing features before building neighborhoods.

**Evaluation design:** Fit each partition on the observed sample. Compare labels on shared rows of two independent subsamples using adjusted Rand index. Check coverage before interpreting agreement. No labels are used for fitting.

**Sanity Check:** Plot reachability in visit order and compare the extracted valleys.

**Question for the experiment.** Does a larger steepness requirement remove shallow valleys? Compare the number of groups and noise coverage at each setting.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum samples | Local scale | Jagged profile | Smooths small groups |
| xi | Required steepness | Many shallow cuts | Misses mild drops |

**Strengths (Pros):**

- Reuses one ordering
- Reveals nesting

**Weaknesses (Cons):**

- Extraction choices matter
- Can be slow

**Time & Space Complexity:** A direct scan takes $O(n^2d)$ time and $O(n)$ extra space when distances are computed on demand. Reordering after insertion may require a new traversal.

</details>

## 7. Problems

1. If the current best reachability is 3 and the next proposal is 5, what value survives?
2. Explain why high reachability alone cannot distinguish a cluster start from noise.
3. Extract both runs by scanning reachability and core distances once. Repeat at a cut of 6.

<details>
<summary>Solution to problem 1</summary>

The stored minimum stays 3. Another explored core already supplied the cheaper connection.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/11_optics.ipynb) · [HDBSCAN](10_hdbscan.md) · [DBSCAN](09_dbscan.md)

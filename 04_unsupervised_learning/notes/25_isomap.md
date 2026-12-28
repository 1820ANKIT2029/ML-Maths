# 04.3.c · Isomap

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/25_isomap.ipynb)

## 1. When does a shortcut distort an entire map?

A road network follows a winding coast. An accidental link across a bay changes routes even for towns far from either endpoint.

Isomap replaces straight distances by shortest routes through the data.

```text
A ---- 1 ---- B ---- 1 ---- C
 \_________ path 2 ________/
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $G$ | Shortest path distance matrix $n\times n$ |
| $H$ | Centering matrix $I-\mathbf1\mathbf1^\top/n$ |
| $B$ | Centered Gram estimate |
| $U,\Lambda$ | Eigenvectors associated with retained positive eigenvalues and the diagonal of these eigenvalues |

$$
B=-\tfrac12 H(G\odot G)H\qquad\tag{1}
$$

Entry $G_{ij}$ is the least total edge length over paths connecting $i$ and $j$. The product $G\odot G$ squares each entry, rather than taking a matrix square. Each row of $Y$ becomes a point whose dot products approximate $B$.

$$
\min_Y\|B-YY^\top\|_F^2\qquad\tag{2}
$$

For centered coordinates squared distances are $b_{ii}+b_{jj}-2b_{ij}$. Multiplication by $H$ on each side annihilates the two repeated norm terms. Replace unknown surface distances by graph paths. For an embedding with at most $r$ coordinates, let $YY^\top=\sum_{j=1}^r s_j v_jv_j^\top$ with orthonormal $v_j$ and $s_j\ge0$. Expanding the loss gives $\|B\|_F^2+\sum_j(s_j^2-2s_jv_j^\top Bv_j)$. Each optimal $s_j$ is $\max(v_j^\top Bv_j,0)$. If $B$ has eigenpairs $(\lambda_i,u_i)$, convexity of $f(t)=\max(t,0)^2$ gives $f(v_j^\top Bv_j)\le\sum_i(v_j^\top u_i)^2 f(\lambda_i)$. Summing over $j$ assigns at most one unit of weight to each eigenvalue and $r$ units in total. The maximum reduction is attained by retaining up to $r$ largest positive eigenpairs, giving $Y=U_r\sqrt{\Lambda_r}$ with zero padding if needed.

## 3. Updating every shortest path after adding an edge

Let $G$ be the old shortest-path matrix of a connected undirected graph with positive edge lengths. Insert a link of length $w$ between vertices $a$ and $b$. A shortest simple route either avoids the link or uses it once in one of two directions.

$$
G'_{ij}=\min\{G_{ij},G_{ia}+w+G_{bj},G_{ib}+w+G_{aj}\}.\qquad\tag{3}
$$

No distance increases. A single mistaken neighbor can change many entries before the centering and eigendecomposition even begin.

## 4. A worked example

![Path distances multiplied by End contrast gives Path contrast.](../diagrams/25_isomap.svg)

Find entry $(1,1)$ of **Path contrast**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}0&1&2\\1&0&1\\2&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\0\\1\end{bmatrix}=\begin{bmatrix}2\\0\\-2\end{bmatrix}\qquad\tag{4}
$$

Three linked points with unit edges have endpoint distance 2. Double-centering their squared distances gives the outer product of $(-1,0,1)$ with itself, so one axis reproduces all paths.

## 5. Algorithm and assumptions

1. Build a neighborhood graph.
2. Compute shortest path distances.
3. Double-center squared paths and diagonalize.

**When to use it.** Densely sampled curved surfaces without holes that strongly distort paths. Graph paths approximate intrinsic distances.

**A point to watch.** A graph can be connected and still contain bad shortcuts.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Check connected components and compare neighborhood retention as k rises.

**Question for the experiment.** Where does the map begin to fold as the number of neighbors rises? Compare the short-range score with the global shape.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbors | Graph connectivity | No finite paths | Shortcuts |
| Dimensions | Retained axes | Large residuals | Noisy detail |

**Strengths (Pros):**

- Unfolds curved surfaces
- Path interpretation

**Weaknesses (Cons):**

- Dense path storage
- Sensitive to shortcuts

**Time & Space Complexity:** Dense shortest paths and eigenanalysis cost $O(n^3)$ time and $O(n^2)$ storage. A landmark-free query combines paths through $k$ neighbors in $O(nk)$ after neighbor search plus projection.

</details>

## 7. Problems

1. What happens if a spurious direct edge of length 0.5 joins the endpoints in the example?
2. Prove the update formula by splitting paths into three cases.
3. Add a unit edge between nodes 1 and 4 on a six-node unit path numbered from 0. Count shortened unordered pairs.

<details>
<summary>Solution to problem 1</summary>

The shortest path falls from 2 to 0.5. The embedding is then asked to put the endpoints unnaturally close.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/25_isomap.ipynb) · [UMAP](24_umap.md) · [Locally Linear Embedding (LLE)](26_lle.md)

# 04.3.e · Laplacian Eigenmaps

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/27_laplacian_eigenmaps.ipynb)

## 1. Which signals change slowly across a network?

Suppose each station broadcasts a value and replaces it by the average of neighboring values. Some signals almost survive this operation. Their coordinates reveal slowly connected parts of the graph.

Laplacian Eigenmaps assigns similar coordinates to strongly connected points.

```text
node A -- 1 -- node B -- 1 -- node C
  -1              0              1      coordinates
        cost 1          cost 1
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $W$ | Nonnegative symmetric edge weights |
| $D$ | Diagonal degree matrix $\operatorname{diag}(W\mathbf1)$ |
| $L$ | Graph Laplacian $D-W$ |
| $Y$ | Embedding with $r$ columns |

$$
L u=\lambda D u\qquad\tag{1}
$$

The graph is counted in both directions, so the factor $1/2$ removes double counting. In row $i$ the Laplacian gives $(LY)_{i:}=\sum_jW_{ij}(y_i-y_j)^\top$. This quantity vanishes when the point equals its weighted neighbor average.

$$
\tfrac12\sum_{ij}W_{ij}\|y_i-y_j\|^2=\operatorname{tr}(Y^\top LY)\qquad\tag{2}
$$

Expand squared distances. The two norm sums each give the degree-weighted sum while cross products give $-2\operatorname{tr}(Y^\top WY)$. Enforce $Y^\top DY=I$ and $Y^\top D\mathbf1=0$ to prevent a constant collapse. For positive degrees set $Z=D^{1/2}Y$ and $A=D^{-1/2}LD^{-1/2}$. Then $Z^\top Z=I$, $Z^\top D^{1/2}\mathbf1=0$ and the cost is $\operatorname{tr}(Z^\top AZ)$. In the eigenbasis of $A$ orthogonal to $D^{1/2}\mathbf1$, each eigenvalue is weighted by its eigenvector's squared projection onto the columns of $Z$. These weights are at most one and sum to $r$, so the $r$ smallest eligible modes minimize the cost. Multiplying $Az=\lambda z$ by $D^{1/2}$ gives $Lu=\lambda Du$ for $u=D^{-1/2}z$.

## 3. From an eigenmap to a random walk

For positive degrees, substitute $L=D-W$ into the generalized eigenproblem. Multiplication by $D^{-1}$ yields

$$
Lu=\lambda Du\iff D^{-1}Wu=(1-\lambda)u.\qquad\tag{3}
$$

The matrix on the left of $u$ averages over one step of a random walk. A small positive $\lambda$ means little change in one step. On a bipartite graph a signal taking $+1$ and $-1$ on opposite sides is averaged entirely over neighbors with the opposite sign. Hence $\lambda=2$ gives a sign flip, which persists in magnitude without being smooth.

## 4. A worked example

![Path Laplacian multiplied by Coordinates gives Local contrast.](../diagrams/27_laplacian_eigenmaps.svg)

Find entry $(1,1)$ of **Local contrast**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&-1&0\\-1&2&-1\\0&-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\0\\1\end{bmatrix}=\begin{bmatrix}-1\\0\\1\end{bmatrix}\qquad\tag{4}
$$

Taking the inner product of the coordinate column and the result gives energy 2, equal to two unit edge differences squared. Constant coordinates give zero but fail the constraints.

## 5. Algorithm and assumptions

1. Form symmetric affinities.
2. Subtract adjacency from the degree matrix.
3. Solve a constrained eigenproblem.

**When to use it.** Graphs or manifold samples with reliable local edges. Active vertices have positive degree and the graph is connected.

**A point to watch.** Each disconnected component contributes a constant zero mode.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Inspect zero eigenvalue multiplicity before interpreting coordinates.

**Question for the experiment.** How does the neighborhood graph change as you add neighbors? Does the smooth embedding still separate adjacent turns?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbors | Edges | Disconnected graph | Lost locality |
| Kernel width | Edge decay | Near-zero weights | Edges nearly equal |

**Strengths (Pros):**

- Graph-based geometry
- Sparse operators

**Weaknesses (Cons):**

- Connectivity sensitive
- Arbitrary orientation

**Time & Space Complexity:** A dense solve costs $O(n^3)$ time and $O(n^2)$ memory. A sparse matrix-vector product costs $O(nk)$ for mean degree $k$. New points require extension or refitting.

</details>

## 7. Problems

1. How many zero modes occur for three disconnected nonempty components?
2. Relate the Laplacian eigenvalues to random-walk eigenvalues and explain the special case 2.
3. Check the constant and alternating signals on a three-node path.

<details>
<summary>Solution to problem 1</summary>

Three. Each component indicator has zero energy. Conversely, zero energy forces equality across every positive-weight edge and therefore along every path. Thus the three indicators span the nullspace.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/27_laplacian_eigenmaps.ipynb) · [Locally Linear Embedding (LLE)](26_lle.md) · [LTSA (Local Tangent Space Alignment)](28_ltsa.md)

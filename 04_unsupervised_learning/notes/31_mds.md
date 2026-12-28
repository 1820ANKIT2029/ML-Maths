# 04.3.i · MDS (Multidimensional Scaling)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/31_mds.ipynb)

## 1. Can every table of distances be drawn exactly?

Four stations form a cycle. Adjacent stations are one stop apart and opposite stations two stops apart. Can straight lines between plotted stations have precisely these lengths?

MDS chooses coordinates whose pairwise distances resemble supplied dissimilarities.

```text
distances AB=1, BC=1, AC=2
          A ---------- B ---------- C
         -1            0            1
```

## 2. Mathematical formulation

There are $n$ objects. The input is a symmetric matrix of pairwise distances. $D^\top$ exchanges the rows and columns of $D$.

| Symbol | Meaning and dimensions |
|---|---|
| $D$ | Input distances $n\times n$ |
| $Y$ | Coordinates $n\times r$ |
| $d_{ij}$ | Current distance $\Vert y_i-y_j\Vert $ |
| $H$ | Centering matrix $I-\mathbf1\mathbf1^\top/n$ |

$$
B=-\tfrac12 H(D\odot D)H\qquad\tag{1}
$$

For $B=YY^\top$, the squared distance between rows $i,j$ equals $B_{ii}+B_{jj}-2B_{ij}$. Centering fixes translation. Rotating or reflecting the map leaves all distances unchanged, so a solution is meaningful only up to these transformations.

$$
\text{stress}=\sum_{i<j}(D_{ij}-d_{ij})^2\qquad\tag{2}
$$

Classical MDS fits the centered Gram matrix $B$ by $YY^\top$. Double centering cancels the two squared norm terms in the distance expansion. For a rank-at-most-$r$ positive semidefinite fit $C$, write $\|B-C\|_F^2=\|B\|_F^2+\|C\|_F^2-2\operatorname{tr}(BC)$. With eigenvalues in descending order, the trace inequality gives $\operatorname{tr}(BC)\le\sum_j\lambda_j(B)\lambda_j(C)$, attained by matching eigenvectors. Hence minimize squared eigenvalue errors by keeping up to $r$ largest positive eigenvalues and zeroing the rest. Scale the retained eigenvectors by the square roots of those eigenvalues to form $Y$.

Metric MDS instead minimizes distance stress. Each unordered pair contributes $2(d_{ij}-D_{ij})\nabla_{y_i}d_{ij}$, with $\nabla_{y_i}d_{ij}=(y_i-y_j)/d_{ij}$ when $d_{ij}>0$. The row gradient is $2\sum_{j\ne i}(1-D_{ij}/d_{ij})(y_i-y_j)$ away from collisions. Use descent or a stress-majorizing update.

## 3. A certificate of non-Euclidean distances

Let $D$ contain these shortest-path distances in cyclic order. The vector $v=(1,-1,1,-1)^\top$ has zero mean, so $Hv=v$. Each row of the squared distance matrix has two ones and a four opposite the diagonal. Multiplication gives $(D\odot D)v=2v$. Consequently

$$
Bv=-\tfrac12 H(D\odot D)Hv=-v.\qquad\tag{3}
$$

A Gram matrix $YY^\top$ would satisfy $v^\top YY^\top v=\|Y^\top v\|^2\ge0$. This negative eigenvalue rules out an exact Euclidean realization in any dimension, even though shortest paths obey the triangle inequality.

## 4. A worked example

![Positions multiplied by Transpose gives Gram matrix.](../diagrams/31_mds.svg)

Find entry $(1,1)$ of **Gram matrix**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}-1\\0\\1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&0&1\end{bmatrix}=\begin{bmatrix}1&0&-1\\0&0&0\\-1&0&1\end{bmatrix}\qquad\tag{4}
$$

Recover distance between rows 1 and 3 from $B_{11}+B_{33}-2B_{13}=4$ by taking its square root. The centered one-dimensional configuration gives distance 2 and zero stress for this line.

## 5. Algorithm and assumptions

1. Check symmetry and zero diagonal.
2. Double-center squared distances for an initial map.
3. Refine metric stress or keep classical coordinates.

**When to use it.** Perceptual distances and pairwise survey data. Input distances are approximately Euclidean in the desired rank.

**A point to watch.** Large negative Gram eigenvalues indicate incompatible Euclidean geometry.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Plot fitted against target distances and inspect stress.

**Question for the experiment.** Does a lower stress after extra iterations imply better nearest-neighbor preservation? Compare stress and trustworthiness.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Dimension | Geometry retained | High stress | Overfits noise |
| Starts | Search breadth | Local solutions | Extra time |

**Strengths (Pros):**

- Uses distances directly
- Inspectable residuals

**Weaknesses (Cons):**

- Quadratic storage
- Orientation arbitrary

**Time & Space Complexity:** Classical dense fitting costs $O(n^3)$ time and $O(n^2)$ space. Metric steps cost $O(n^2r)$. Adding objects needs placement or joint refitting.

</details>

## 7. Problems

1. Why can distances never identify the origin of a map?
2. Exhibit a metric on four vertices whose centered Gram matrix has a negative eigenvalue.
3. Construct the cycle distances and calculate the spectrum after double centering.

<details>
<summary>Solution to problem 1</summary>

A common translation cancels from every pairwise difference. Centering chooses one representative.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/31_mds.ipynb) · [Hessian LLE](30_hessian_lle.md) · [Sammon Mapping](32_sammon_mapping.md)

# 04.3.a · t-SNE

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/23_t_sne.ipynb)

## 1. Does matching neighborhoods require matching distances?

A point in a crowded city and one in a village may have neighbors at very different distances. We want each to distribute its attention over a comparable number of people.

t-SNE places similar observations close together in a low-dimensional plot.

```text
input affinity P       map affinity Q
A ===== B  0.25        A --- B  0.167
                     attraction closes the gap
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $P,Q$ | Symmetric high and low affinity matrices $n\times n$ with zero diagonals and total one |
| $Y$ | Map coordinates $n\times r$ |
| $D_{ij}$ | Squared input distance |
| $\sigma_i$ | Local bandwidth |

$$
p_{j\mid i}\propto e^{-D_{ij}/(2\sigma_i^2)},\quad p_{ij}=\frac{p_{j\mid i}+p_{i\mid j}}{2n}\qquad\tag{1}
$$

The conditional probability $p_{j\mid i}$ describes the chance of choosing $j$ as a neighbor of $i$. Perplexity is $2^{-\sum_j p_{j\mid i}\log_2 p_{j\mid i}}$. A search for $\sigma_i$ matches this effective neighborhood size. The sum in the objective excludes self-pairs.

$$
L=\sum_{i\ne j}p_{ij}\log(p_{ij}/q_{ij})\qquad\tag{2}
$$

Normalize $p_{j\mid i}$ over other rows. Set $T_{ij}=(1+\|y_i-y_j\|^2)^{-1}$ off diagonal and normalize by the global sum to get $Q$. Write $Z_T=\sum_{i\ne j}T_{ij}$, with zero diagonal for $T$. Since $\sum_{i\ne j}p_{ij}=1$, the terms depending on $Y$ are $-\sum_{i\ne j}p_{ij}\log T_{ij}+\log Z_T$. Differentiating in $y_i$ gives contributions $-(p_{ij}-q_{ij})\nabla_{y_i}\log T_{ij}$ per ordered pair. Here $\nabla_{y_i}\log T_{ij}=-2T_{ij}(y_i-y_j)$, and the reversed pair contributes equally by symmetry. Summing gives $A=(P-Q)\odot T$ and $\nabla_Y L=4[\operatorname{diag}(A\mathbf1)-A]Y$. Subtract a scaled gradient. Underrepresented close pairs attract.

## 3. Why the bandwidth search works

Fix row $i$. Write $d_j$ for its squared distances to other rows, $\beta=1/(2\sigma_i^2)$ and $Z=\sum_j e^{-\beta d_j}$. The conditional probabilities are $p_j=e^{-\beta d_j}/Z$. With natural logarithms their entropy is

$$
H=-\sum_j p_j\log p_j=\log Z+\beta E_p[d],\qquad \frac{dH}{d\beta}=-\beta\operatorname{Var}_p(d).\qquad\tag{3}
$$

Indeed $(\log Z)'=-E_p[d]$ and differentiating the normalized mean gives $-E_p[d^2]+E_p[d]^2$. Hence perplexity $e^H$ increases with bandwidth unless all distances tie. Ties among nearest neighbors put a lower limit on the attainable perplexity.

## 4. A worked example

![Symmetric P multiplied by Ones gives Row masses.](../diagrams/23_t_sne.svg)

Find entry $(1,1)$ of **Row masses**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}0&1/4&1/8\\1/4&0&1/8\\1/8&1/8&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}3/8\\3/8\\1/4\end{bmatrix}\qquad\tag{4}
$$

The row masses sum to 1. If $Q$ instead assigns $1/6$ to each off-diagonal entry, the first pair has $p-q=1/12>0$, so the gradient pulls those rows closer.

## 5. Algorithm and assumptions

1. Convert distances into neighbor probabilities.
2. Compare them with heavy-tailed map probabilities.
3. Move coordinates to reduce relative entropy.

**When to use it.** Exploration of medium-sized feature tables. Neighborhood distances are meaningful and perplexity is below sample count.

**A point to watch.** Island areas do not estimate population density.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Compare trustworthiness for multiple perplexities and seeds.

**Question for the experiment.** Which perplexity preserves nearby points best by trustworthiness? Can you infer meaningful distances between separated islands from this score?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Perplexity | Effective neighbors | Tiny islands | Local detail lost |
| Learning rate | Step size | Crowding | Unstable layout |

**Strengths (Pros):**

- Local groups visible
- Flexible geometry

**Weaknesses (Cons):**

- Nonconvex
- Global spacing unreliable

**Time & Space Complexity:** Exact gradient steps use $O(n^2r)$ time and $O(n^2)$ storage. The joint fit has no standard direct query transform.

</details>

## 7. Problems

1. What perplexity corresponds to four equally likely neighbors?
2. Differentiate conditional entropy and use its sign to justify binary search for the bandwidth.
3. Calculate perplexity for three inverse bandwidths and check its ordering.

<details>
<summary>Solution to problem 1</summary>

The entropy is two bits, giving perplexity $2^2=4$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/23_t_sne.ipynb) · [UMAP](24_umap.md) · [Isomap](25_isomap.md)

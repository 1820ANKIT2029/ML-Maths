# 04.3.b · UMAP

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/24_umap.ipynb)

## 1. How far apart should a pair of neighbors be drawn?

An edge can express partial similarity. If its strength is one quarter, what plotted distance would make that pair alone satisfied?

UMAP constructs a weighted neighbor graph and learns a layout representing its edges.

```text
i -- 0.5 --> j
i <-- 0.5 -- j    union = 0.5 + 0.5 - 0.25 = 0.75
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $A$ | Directed memberships $n\times n$ |
| $\rho_i,\sigma_i$ | Local offset and positive scale |
| $P,Q$ | Graph and map edge strengths |
| $a,b$ | Positive shape constants |
| $Y$ | Map rows $y_i$ |

$$
A_{ij}=\exp[-\max(0,D_{ij}-\rho_i)/\sigma_i]\qquad\tag{1}
$$

Graph memberships are edge strengths rather than a single probability distribution summing to one. For a given pair $P_{ij}$ is the target and $Q_{ij}$ is the layout's value. Both the presence and absence of an edge enter the cost.

$$
L=-\sum_{i<j}[P_{ij}\log Q_{ij}+(1-P_{ij})\log(1-Q_{ij})]\qquad\tag{2}
$$

Here $D_{ij}$ is distance on a neighbor edge. Else set $A_{ij}=0$. The fuzzy union uses the product rule for overlap, $1-(1-A_{ij})(1-A_{ji})$, giving $P=A+A^\top-A\odot A^\top$. The map uses $Q_{ij}=(1+a\|y_i-y_j\|^{2b})^{-1}$. For one pair the derivative in $Q$ is $(Q-P)/(Q(1-Q))$. Implementations sample edges and negative pairs, changing the effective weighting from the full cross-entropy shown.

## 3. A target distance for one edge

Hold one high-dimensional edge weight $0<p<1$ fixed. Write $q=1/(1+a d^{2b})$ for its low-dimensional counterpart at distance $d$ with $a,b>0$. Differentiating the binary cross entropy $\ell$ gives

$$
\frac{\partial\ell}{\partial q}=-\frac p q+\frac{1-p}{1-q}=\frac{q-p}{q(1-q)}.\qquad\tag{3}
$$

For $0<q<1$ the derivative has the sign of $q-p$. The unique minimum occurs at $q=p$, hence $d=((1/p-1)/a)^{1/(2b)}$. Many such preferred distances cannot coexist in a plane. The full layout must compromise, and sampled updates need not weight every pair equally.

## 4. A worked example

![Graph P multiplied by Ones gives Weighted degree.](../diagrams/24_umap.svg)

Find entry $(2,1)$ of **Weighted degree**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}0&3/4&0\\3/4&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}3/4\\7/4\\1\end{bmatrix}\qquad\tag{4}
$$

Two directed memberships of 0.5 combine to $0.5+0.5-0.25=0.75$. An incident edge of strength 1 makes the middle node's total 1.75. These weights need not sum to one.

## 5. Algorithm and assumptions

1. Find local neighbors and distance scales.
2. Combine directed edge weights.
3. Optimize attractive and repulsive pair updates.

**When to use it.** Visualization of nonlinear data at several neighborhood scales. A local metric captures useful relationships.

**A point to watch.** Minimum distance shapes the low-dimensional curve and is not a hard separation constraint.

## 6. Experimental design

**Preprocessing Required:** Choose units before computing distances. Check for duplicates and disconnected neighborhoods.

**Evaluation design:** These are joint embeddings $Y=F(X)$. Refit on the same rows at different settings and compare local rank preservation with trustworthiness. These are in-sample diagnostics, not a forecast for unseen rows.

**Sanity Check:** Compare trustworthiness and graph connectivity as neighbor count varies.

**Question for the experiment.** How does changing neighborhood size alter local trustworthiness and the apparent continuity of the roll?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbors | Graph scale | Disconnected islands | Oversmoothing |
| Minimum distance | Map compactness | Artificial clumps | Blurs groups |

**Strengths (Pros):**

- Sparse graph
- Can transform new rows

**Weaknesses (Cons):**

- Seed dependence
- Density distortion

**Time & Space Complexity:** Exact neighbor construction costs $O(n^2d)$. A sparse $k$-neighbor graph uses $O(nk)$ memory. Sampled epochs cost roughly $O(nkr)$ at fixed negative rate. A query needs neighbor search and local placement.

</details>

## 7. Problems

1. If an edge has directed strengths 1 and 0.2, what is its union strength?
2. Solve for the ideal isolated edge length and explain why the answer seldom holds for every edge at once.
3. For unit curve parameters and edge strength 0.25 compare the optimum with two nearby distances.

<details>
<summary>Solution to problem 1</summary>

It is $1+0.2-1(0.2)=1$. A fully present edge stays present.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/24_umap.ipynb) · [t-SNE](23_t_sne.md) · [Isomap](25_isomap.md)

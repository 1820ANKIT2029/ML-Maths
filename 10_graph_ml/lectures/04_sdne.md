# 10.1d · SDNE · Structural Deep Network Embedding

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_sdne.md) · [Lecture](../lectures/04_sdne.md) · [Notebook](../notebooks/04_sdne.ipynb)

**Syllabus coverage.** SDNE

## 1. How do we preserve both direct links and the shape of an entire neighborhood?

SDNE compresses each adjacency row using an autoencoder. It learns to reconstruct neighbor patterns and also pulls vertices joined by edges toward each other. This is useful when similarity depends on a nonlinear combination of many links.

![SDNE · Structural Deep Network Embedding · The decoder must remember who is linked. The smoothness term also penalizes distant embeddings of B and C because they are neighbors.](../diagrams/04_sdne.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $A$ | symmetric n by n adjacency |
| $D,L$ | degree matrix and graph Laplacian |
| $Z$ | n by d latent codes with rows z |
| $B$ | entry weights equal to $b>1$ on edges and one elsewhere |
| $\alpha,\lambda$ | smoothness and weight penalties |
| $\theta$ | network parameters |

$$
Z=f_\theta(A),\quad \hat A=g_\theta(Z),\quad L=D-A,\qquad J=\|B\odot(\hat A-A)\|_F^2+\alpha\operatorname{tr}(Z^\top LZ)+\lambda\|\theta\|_2^2\tag{1}
$$

The encoder f and decoder g act on each row with shared parameters. Squaring the weighted residual gives an observed edge $b^2$ times the weight of a missing edge. Expand each squared difference in the smoothness penalty. Symmetry makes the two self-norm sums equal.

$$
\tfrac12\sum_{ij}A_{ij}\|z_i-z_j\|^2=\operatorname{tr}(Z^\top LZ),\qquad \nabla_Z\operatorname{tr}(Z^\top LZ)=2LZ\tag{2}
$$

The self-norm terms give $\sum_i D_{ii}\|z_i\|^2$ and the cross term is $-\sum_{ij}A_{ij}z_i^\top z_j$. These are the two traces for $D$ and $-A$. Differentiating the two occurrences of $Z$ gives $(L+L^\top)Z=2LZ$. Each row of $LZ$ sums weighted differences from neighbors.

For the notebook decoder $\hat A=ZV$ and $\lambda=0$, let $R=2B\odot B\odot(\hat A-A)$. Since $d\hat A=dZ\,V+Z\,dV$, the gradients are $RV^\top+2\alpha LZ$ for the codes and $Z^\top R$ for the decoder weights. Backpropagate the code gradient through the encoder. A constant embedding has zero smoothness cost but generally cannot reconstruct distinct rows.

## 3. A worked example

Multiply **Path Laplacian** by **Scalar codes**. Predict the shape of **Local differences** and compute its top-left entry.

![Path Laplacian times Scalar codes gives Local differences](../diagrams/matrix/04_sdne.svg)

$$
\begin{bmatrix}1&-1&0\\-1&2&-1\\0&-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\2\\3\end{bmatrix}=\begin{bmatrix}-2\\1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (-1)(2) + (0)(3)=-2$. The product is (-2, 1, 1) transposed. Its dot product with the codes is five, matching the sum of squared edge gaps four and one.

### How large is a single smoothing update?

Use the worked codes and apply gradient descent to the smoothness term alone with unit coefficient and step size 0.1.

$$
Z'=Z-0.2LZ=(0.4,1.8,2.8)^\top,\qquad J_{\rm smooth}'=1.4^2+1^2=2.96\tag{4}
$$

The energy falls from five and the sum of codes stays five because $\mathbf1^\top L=0$. More generally a pure smoothing step with learning rate $\eta$ multiplies each mode of Laplacian eigenvalue $\mu$ by $1-2\eta\mu$. Its energy scales by $(1-2\eta\mu)^2$. For nonnegative undirected weights and $\mu_{\max}>0$, all nonconstant positive-energy modes shrink when $0<\eta<1/\mu_{\max}$. Here the eigenvalues are $0,1,3$ and $\eta=0.1$.

## 4. Why increase the edge weight?

A sparse graph has many more zeros than ones. Predicting almost all zeros can give low average loss while missing most links.

### What prevents a constant solution?

Reconstruction of different rows demands distinct latent information. Very high smoothness weight can still swamp this signal.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Smoothness weight | neighbor agreement | connected points drift | embeddings collapse |

**Strength.** Joint training captures two kinds of proximity.

**Assumptions and limitations.** Dense reconstruction can be expensive. Keep held-out links out of both loss terms and encoder inputs.

**Time and space.** With one hidden layer of width d a dense full pass takes $O(n^2d)$ work and $O(n^2+nd)$ storage.

## 6. Experiment

Compare pure smoothing with an anchored update. Then train a nonlinear adjacency autoencoder with an explicit smoothness penalty.

<details>
<summary>Worked solution</summary>

Unanchored energy falls and the mean stays fixed. Inspect the reconstruction error and smoothness separately as the network learns.

</details>

## 7. Problem set

1. Why increase the edge weight?
2. What prevents a constant solution?
3. Compare pure smoothing with an anchored update. Then train a nonlinear adjacency autoencoder with an explicit smoothness penalty.

[Open the problem set](../notebooks/04_sdne.ipynb) · [LINE · Large-scale Information Network Embedding](../notes/03_line.md) · [Graph Neural Network Families](../notes/07_gnn_families.md)

Further reading · [SDNE](https://www.kdd.org/kdd2016/subtopic/view/structural-deep-network-embedding)

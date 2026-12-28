# 06.7a · GCN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/46_gcn.md) · [Full lecture](../lectures/46_gcn.md) · [Problem set](../notebooks/46_gcn.ipynb)

**Syllabus coverage.** GCN

## 1. Why divide a neighbor's message by degree?

A popular hub receives more messages than a peripheral node even when all neighbors carry the same information.

A graph convolution combines adjacent node features using degree-normalized weights and a shared feature map.

![node features → add self-loops → normalize edges → aggregate and project](../diagrams/46_gcn.svg)

## 2. Mathematical formulation

Give every node a self-loop. Rescale each edge by the degrees of its endpoints, then combine the transformed features of adjacent nodes.

| Symbol | Meaning and shape |
|---|---|
| $A$ | n by n adjacency |
| $D$ | degree matrix after adding loops |
| $H$ | n by d features |
| $W$ | d by h weights |
| $S$ | symmetric normalized propagation matrix |
| $N(i),\sigma$ | original neighbors and activation |

$$
S=D^{-1/2}(A+I)D^{-1/2},\quad H'=\sigma(SHW)\tag{1}
$$

Use a symmetric, nonnegative adjacency with no initial self-loops. The neighbor sum below uses unit edge weights. For weighted edges include the factor $(A+I)_{ij}$ in each numerator. Degree $D_{ii}$ is the sum of row $i$ of $A+I$. Multiplication by $S$ gives one weighted sum per node.

$$
H'_i=\sigma\left(\sum_{j\in N(i)\cup\{i\}}\frac{H_jW}{\sqrt{D_{ii}D_{jj}}}\right)\tag{2}
$$

For node classification fit cross entropy only on training labels. A transductive graph can expose unlabeled neighbors when the intended evaluation protocol allows those edges.

**Key assumptions.** The spectral smoothing argument assumes a connected undirected graph, nonnegative weights and self-loops. Disconnected components retain separate modes.

## 3. A worked example

Find entry $(1,1)$ of **Smoothed** by pairing the first row of **Normalized graph** with the first column of **Node signals**. Predict the output shape first.

![Normalized graph times Node signals gives Smoothed.](../diagrams/matrix/46_gcn.svg)

$$
\begin{bmatrix}1/2&1/2\\1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\6\end{bmatrix}=\begin{bmatrix}4\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (1/2)(6)=4$. Two connected nodes with self-loops both become 4. One pass erases their difference on this graph.

## 4. Which direction survives repeated smoothing?

Let $u=D^{1/2}\mathbf1$. Then $Su=D^{-1/2}(A+I)\mathbf1=u$. To see why the other modes decay, let $B=A+I$ and $z=D^{-1/2}v$. Expanding the squares yields $v^\top(I\pm S)v=\tfrac12\sum_{ij} B_{ij}(z_i\pm z_j)^2$. Both forms are nonnegative, so the eigenvalues of symmetric $S$ lie in $[-1,1]$. The minus form vanishes only for constant $z$ by connectivity. The plus form vanishes only for $z=0$ because every node has a loop. Hence only the span of $u$ has eigenvalue one, and all other modes decay in powers of $S$. Repeated averaging can destroy node distinctions.

### Does symmetric normalization preserve constant features?

Take a three-node path with one self-loop per node. Degrees are $(2,3,2)$. Multiply the normalized matrix by a constant column.

$$
S\mathbf1=(1/2+1/\sqrt6,\ 1/3+2/\sqrt6,\ 1/2+1/\sqrt6)^\top.\tag{4}
$$

The center exceeds one and the endpoints fall below one. A row-normalized random walk would preserve constants, so these normalization choices can be distinguished numerically.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Depth | message range | limited context | oversmoothing |

**Strength.** Sparse multiplication respects graph structure.

**Limitation.** Neighbor mixing can hurt when linked nodes have opposing labels.

**Time and space.** Project first for $O(ndh+Eh)$ work on $E$ stored edges. Sparse structure uses $O(E)$ memory.

## 6. Experiment

Propagate one feature on a cycle with self-loops. Compare variance and total mass over depth.

<details>
<summary>Interpret the result</summary>

On this regular graph normalization preserves the sum. General irregular graphs preserve the degree-weighted mode instead.

</details>

## 7. Problem set

1. Which direction survives repeated smoothing?
2. Find entry $(1,1)$ of **Smoothed** by pairing the first row of **Normalized graph** with the first column of **Node signals**. Predict the output shape first.
3. Propagate one feature on a cycle with self-loops. Compare variance and total mass over depth.

[Work through the calculations](../notebooks/46_gcn.ipynb) · [GAT / GATv2](../notes/47_gat.md) · [GIN](../notes/50_gin.md)

Further reading · [Research paper · arXiv 1609.02907](https://arxiv.org/abs/1609.02907)

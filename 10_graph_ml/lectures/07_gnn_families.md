# 10.2a · Graph Neural Network Families

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_gnn_families.md) · [Lecture](../lectures/07_gnn_families.md) · [Notebook](../notebooks/07_gnn_families.ipynb)

**Syllabus coverage.** Full GNN listing (see Module 06)

## 1. Which part of a graph neural network determines how much a neighbor matters?

A node updates its representation by collecting messages. Imagine students exchanging summaries. Some models average every summary, some select a sample, and others learn whom to listen to. The update must handle varying neighborhood sizes and arbitrary node numbering.

![Graph Neural Network Families · Attention weights sum to one at V. Reordering neighbors and their paired weights leaves the weighted sum unchanged.](../diagrams/07_gnn_families.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $H,H'$ | current and updated node feature matrices |
| $N(i)$ | neighbors sending to node i |
| $e_{ji}$ | edge attributes |
| $M,U$ | message and update functions |
| $A$ | binary undirected adjacency without loops |
| $W$ | shared feature projection |

$$
m_i=\sum_{j\in N(i)}M(h_i,h_j,e_{ji}),\quad h_i'=U(h_i,m_i),\qquad H'=\sigma(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}HW)\tag{1}
$$

A message passing neural network (MPNN) specifies M and U. The graph convolutional network (GCN) on the right uses $\tilde A=A+I$, row degrees $\tilde D$ and activation $\sigma$. Each edge has weight $1/\sqrt{\tilde d_i\tilde d_j}$. GraphSAGE can concatenate the center with a sampled neighbor mean. GIN applies a multilayer network to $(1+\epsilon)h_i+\sum_j h_j$, where the sum is over neighbors and $\epsilon$ sets the self-weight.

$$
\alpha_{ij}=\frac{\exp(s_{ij})}{\sum_{k\in N(i)}\exp(s_{ik})},\qquad h'_i=\sigma\left(\sum_{j\in N(i)}\alpha_{ij}W^\top h_j\right)\tag{2}
$$

The matrix convention $H W$ makes the projected column $W^\top h_j$. Attention requires a nonempty neighborhood, which a self-loop can supply. Graph attention (GAT) learns scores $s_{ij}$ from projected endpoints. GATv2 moves the nonlinearity before the final scoring vector so neighbor ranking can depend on the query. Temporal Graph Networks update memory in event order. Graph Transformers can attend globally. Graphormer adds structural and distance information. GPS combines local message passing and global attention. Train through the task loss by backpropagation.

#### Architecture guide

For one receiver, ask which messages arrive, which coefficients depend on the data and which information is lost in aggregation. Each linked lesson has a corresponding notebook in Module 06.

| Family | Distinguishing operation |
|---|---|
| [GCN](../../06_deep_learning/notes/46_gcn.md) | Weight neighbors using degrees after adding self-loops. |
| [GAT and GATv2](../../06_deep_learning/notes/47_gat.md) | Normalize learned pair scores over neighbors. GATv2 can change the ranking with the receiving node. |
| [GraphSAGE](../../06_deep_learning/notes/48_graphsage.md) | Sample neighbors and combine their summary with the center. The same function can embed an unseen node. |
| [MPNN](../../06_deep_learning/notes/49_mpnn.md) | Construct messages from both endpoints and any available edge features. |
| [GIN](../../06_deep_learning/notes/50_gin.md) | Use a sum and a neural update to retain information about multiplicity. |
| [Temporal Graph Networks](../../06_deep_learning/notes/51_temporal_graphs.md) | Maintain node memory using events observed before the prediction time. |
| [Graph Transformers](../../06_deep_learning/notes/52_graph_transformers.md) | Include structural information in attention. Graphormer biases attention by graph structure. GPS combines local and global blocks. |

## 3. A worked example

Multiply **Receiving weights** by **Features**. Predict the shape of **Aggregated states** and compute its top-left entry.

![Receiving weights times Features gives Aggregated states](../diagrams/matrix/07_gnn_families.svg)

$$
\begin{bmatrix}1/5&1/2&3/10\\1/2&0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\2&1\\3&2\end{bmatrix}=\begin{bmatrix}21/10&11/10\\2&1\end{bmatrix}\tag{3}
$$

The first entry is $(1/5)(1) + (1/2)(2) + (3/10)(3)=21/10$. The first receiver gets (2.1, 1.1). A neighbor with zero weight contributes nothing to the second receiver. These are pre-activation outputs with identity projection.

### Why does relabeling commute with graph convolution?

Let P permute node rows, S be the normalized adjacency and f be one GCN layer. After relabeling, the loop-augmented adjacency becomes $P\tilde A P^\top$. Its row sums are $P\tilde A\mathbf1$, so the inverse square-root degree matrix becomes $P\tilde D^{-1/2}P^\top$. Multiplying the three relabeled factors gives $PSP^\top$.

$$
f(PSP^\top,PH)=\sigma(PSP^\top PHW)=P\sigma(SHW)\tag{4}
$$

Permutation matrices obey $P^\top P=I$ and an entrywise activation commutes with row permutations. This is permutation equivariance. Summing output rows then gives an invariant graph vector.

## 4. How can GIN tell one neighbor from three identical ones?

A nonzero vector summed three times differs from one copy. Mean aggregation gives the same output in both cases.

### Can depth reveal which of two identical disconnected copies came first?

With identical features and shared weights each component receives matching messages. No ordering information is present.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Layer count | message reach | distant evidence missed | states become too similar |

**Strength.** Shared updates work on varying graph sizes.

**Assumptions and limitations.** Aggregation can erase counts. A mean of two identical vectors equals either one.

**Time and space.** With n nodes, m edges and width d a sparse GCN layer costs $O(nd^2+md)$ work and $O(nd+m+d^2)$ storage. Dense attention adds quadratic score storage.

## 6. Experiment

Implement symmetric GCN normalization and test a permutation. Inspect repeated propagation, then fit a classifier with two labelled nodes.

<details>
<summary>Worked solution</summary>

The relabeling error should vanish. On the three-node path, both endpoints give the middle node weight $1/\sqrt6$ and themselves weight $1/2$. Subtracting the endpoint updates cancels the middle feature and halves the difference at every linear step. Only labelled rows contribute directly to the loss. Unlabelled neighbors can still influence the gradient through the aggregated features.

</details>

## 7. Problem set

1. How can GIN tell one neighbor from three identical ones?
2. Can depth reveal which of two identical disconnected copies came first?
3. Implement symmetric GCN normalization and test a permutation. Inspect repeated propagation, then fit a classifier with two labelled nodes.

[Open the problem set](../notebooks/07_gnn_families.ipynb) · [Node, Link and Graph Prediction](../notes/08_graph_tasks.md) · [Inductive and Transductive Graph Learning](../notes/09_inductive_transductive.md) · [Relational Graph Convolutional Networks](../notes/14_rgcn.md)

Further reading · [MPNN](https://arxiv.org/abs/1704.01212) · [GCN](https://arxiv.org/abs/1609.02907) · [GAT](https://arxiv.org/abs/1710.10903) · [GIN](https://arxiv.org/abs/1810.00826) · [GraphSAGE](https://arxiv.org/abs/1706.02216)

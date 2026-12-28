# 10.2c · Inductive and Transductive Graph Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_inductive_transductive.md) · [Lecture](../lectures/09_inductive_transductive.md) · [Notebook](../notebooks/09_inductive_transductive.ipynb)

**Syllabus coverage.** Inductive vs Transductive GNNs

## 1. What can a model do when a new vertex arrives after training?

A campus graph gains a new student. A lookup table has no learned row for that student. A shared neighborhood function can compute one from known attributes and permitted connections. The evaluation protocol determines what was visible during fitting.

![Inductive and Transductive Graph Learning · The orange node and its edge are absent from an inductive training graph. They can enter when the node arrives if deployment exposes that edge.](../diagrams/09_inductive_transductive.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $A$ | available adjacency |
| $D$ | diagonal degrees |
| $X$ | n by p features |
| $W$ | 2p by d shared weights |
| $M$ | neighbor means |
| $T$ | training label indices |

$$
M=D^{-1}AX,\qquad H=\sigma([X\;M]W)\tag{1}
$$

Read $D^{-1}$ as the diagonal of reciprocals on positive degrees and zero elsewhere, giving an isolated vertex mean zero. Horizontal concatenation keeps self and neighbor features distinct. The shared weights have the same shape for every graph size. For transductive node classification the full graph may be visible with validation and test labels hidden. An inductive split excludes future nodes and incident edges during training.

$$
L=-\frac1{|T|}\sum_{i\in T}\log P_{i,y_i},\qquad P=\operatorname{softmax}_{\rm row}(HV)\tag{2}
$$

Here V maps embeddings to class logits and $y_i$ is the known class. Optimize W and V on the training graph. Masking labels does not remove feature paths through test nodes. Recompute degrees, normalization and sampling distributions after an inductive split.

## 3. A worked example

Multiply **Self and mean** by **Shared weights**. Predict the shape of **New states** and compute its top-left entry.

![Self and mean times Shared weights gives New states](../diagrams/matrix/09_inductive_transductive.svg)

$$
\begin{bmatrix}2&4\\4&2\\6&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}3\\3\\9/2\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1/2) + (4)(1/2)=3$. Use the identity activation. The first two rows use the original two-node graph. The last row represents a new student with feature six connected to both original students, giving a neighbor mean of three. This stacks two training outputs with one inference output. Recomputing every row on the expanded undirected graph would also change the first two means to five and four. The frozen map returns 4.5 without adding a parameter.

### How much can a hidden test label mask fail to hide?

Node A has one training neighbor with feature four. A future node of value ten joins it. Compare the original and full-graph means at A.

$$
m_A^{\rm train}=4,\qquad m_A^{\rm full}=(4+10)/2=7\tag{4}
$$

The update changes by 1.5 under equal self and neighbor weights. The new label never entered the computation. This is valid only when the new node was allowed to be visible.

## 4. Does using a GCN imply transductive evaluation?

No. A shared GCN can be applied to a new graph with compatible attributes. The split and visibility of evidence define the protocol.

### Can learned node IDs serve an unseen graph?

New IDs have no trained vectors. Supply transferable features or a separate inference procedure and test that procedure explicitly.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Sampled fanout | neighbors seen per layer | noisy means | expensive batches |

**Strength.** Attribute-based maps can generalize to new graphs.

**Assumptions and limitations.** An unseen feature schema or changed edge semantics can invalidate transfer. Use training-only feature statistics.

**Time and space.** One sampled layer for b seeds and k neighbors costs $O(bkp+bpd)$ time and $O(bkp+pd+bd)$ storage before sharing repeated samples.

## 6. Experiment

Freeze an averaging layer. Compare states before and after inserting one node. Perturb the new feature and check which earlier states change.

<details>
<summary>Worked solution</summary>

The training-only computation is unchanged. A full-graph update changes an adjacent training node even with all labels hidden.

</details>

## 7. Problem set

1. Does using a GCN imply transductive evaluation?
2. Can learned node IDs serve an unseen graph?
3. Freeze an averaging layer. Compare states before and after inserting one node. Perturb the new feature and check which earlier states change.

[Open the problem set](../notebooks/09_inductive_transductive.ipynb) · [Graph Neural Network Families](../notes/07_gnn_families.md) · [Node, Link and Graph Prediction](../notes/08_graph_tasks.md)

Further reading · [GraphSAGE](https://arxiv.org/abs/1706.02216) · [GCN](https://arxiv.org/abs/1609.02907) · [OGB](https://arxiv.org/abs/2005.00687)

# 10.2b · Node, Link and Graph Prediction

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_graph_tasks.md) · [Lecture](../lectures/08_graph_tasks.md) · [Notebook](../notebooks/08_graph_tasks.ipynb)

**Syllabus coverage.** Node / Link / Graph tasks

## 1. What changes when the prediction belongs to a node, an edge or an entire graph?

One encoder can represent a social network for several questions. A node head classifies a person, a link head ranks possible connections and a graph head describes the entire community. Choose the unit of prediction before constructing a split.

![Node, Link and Graph Prediction · Classify A, estimate the dashed A–C link, or pool all nodes in each component. The dashed link is excluded from the encoder.](../diagrams/08_graph_tasks.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d encoded node rows |
| $W_n,W_g$ | node and graph classifier weights |
| $R$ | d by d relation matrix |
| $S$ | g by n graph membership matrix |
| $Y$ | one-hot targets |
| $\mathcal T$ | training examples |

$$
P_n=\operatorname{softmax}_{\rm row}(HW_n),\quad P_{ij}=\sigma(h_i^\top R h_j),\quad P_g=\operatorname{softmax}_{\rm row}(SHW_g)\tag{1}
$$

Membership entry $S_{ai}$ is one when node i belongs to graph a. Replace each row by its normalized version for mean pooling. A sigmoid converts each pair score to a binary probability. Use two classes for a link if writing all three objectives with the same cross-entropy notation.

$$
L=-\frac1{|\mathcal T|}\sum_{a\in\mathcal T}\sum_c Y_{ac}\log P_{ac},\qquad \nabla_{W_g}L=(S_{\mathcal T}H)^\top(P_{\mathcal T}-Y_{\mathcal T})/|\mathcal T|\tag{2}
$$

For training graphs let $F=S_{\mathcal T}H$ and $Z=FW_g$. Each row loss before averaging is $\log\sum_c e^{Z_{ac}}-\sum_cY_{ac}Z_{ac}$. Thus $\nabla_Z L=E=(P_{\mathcal T}-Y_{\mathcal T})/|\mathcal T|$. Since $dZ=S_{\mathcal T}\,dH\,W_g+F\,dW_g$, the classifier receives $F^\top E$ and the encoder receives $S_{\mathcal T}^\top E W_g^\top$. Split by entity, edge or graph according to deployment and exclude reverse copies of held-out undirected links.

## 3. A worked example

Multiply **Membership** by **Node features**. Predict the shape of **Graph sums** and compute its top-left entry.

![Membership times Node features gives Graph sums](../diagrams/matrix/08_graph_tasks.svg)

$$
\begin{bmatrix}1&1&1&0&0\\0&0&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&2\\1&1\\2&0\\0&2\end{bmatrix}=\begin{bmatrix}2&3\\2&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(0) + (1)(1) + (0)(2) + (0)(0)=2$. The two graph vectors are (2,3) and (2,2). Their means are (2/3,1) and (1,1). Sum pooling preserves evidence about group size.

### Why is sum pooling independent of node order?

Let P permute feature rows and permute membership columns consistently. Graph labels keep their order.

$$
H'=PH,\quad S'=SP^\top,\quad S'H'=SP^\top PH=SH\tag{4}
$$

The paired permutation cancels. Reordering features alone would assign observations to the wrong graphs. For the other heads, $H'W_n=P(HW_n)$ and $H'R(H')^\top=P(HRH^\top)P^\top$. Row softmax follows the row permutation and the entrywise sigmoid follows both permutations.

## 4. Why can a dot product fail for a follows relation?

Swapping the endpoints leaves a dot product unchanged. A nonsymmetric relation matrix or separate source and target maps can represent direction.

### Which metric fits a sparse recommendation task?

Recall at K or reciprocal rank measures retrieval among candidates. Accuracy over all possible pairs can reward always predicting absence.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Negative ratio | nonedges per positive | weak ranking contrast | training prior distorted |

**Strength.** Reuses the encoder across tasks.

**Assumptions and limitations.** Unobserved links can be real but unrecorded. Sample plausible negatives and report the candidate population.

**Time and space.** For d features and c classes, dense node logits cost $O(ndc)$. Pooling costs $O(nd)$ and a dense bilinear link costs $O(d^2)$ per pair. Store $O(nd)$ node values.

## 6. Experiment

Build node, link and graph outputs from one feature matrix. Relabel the nodes and test all three transformation rules.

<details>
<summary>Worked solution</summary>

Node outputs permute by rows, pair scores permute on both axes and pooled vectors stay fixed.

</details>

## 7. Problem set

1. Why can a dot product fail for a follows relation?
2. Which metric fits a sparse recommendation task?
3. Build node, link and graph outputs from one feature matrix. Relabel the nodes and test all three transformation rules.

[Open the problem set](../notebooks/08_graph_tasks.ipynb) · [Graph Neural Network Families](../notes/07_gnn_families.md) · [Inductive and Transductive Graph Learning](../notes/09_inductive_transductive.md) · [OpenKE and PyKEEN · Reproducible Link Prediction](../notes/17_kge_toolkits.md)

Further reading · [OGB](https://arxiv.org/abs/2005.00687) · [MPNN](https://arxiv.org/abs/1704.01212)

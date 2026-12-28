# 06.7b · GAT / GATv2

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/47_gat.md) · [Full lecture](../lectures/47_gat.md) · [Problem set](../notebooks/47_gat.ipynb)

**Syllabus coverage.** GAT / GATv2

## 1. Can two nodes rank the same neighbors differently?

A restaurant reviewer might value location while another values price. A useful attention rule should permit their preferred neighbor order to change.

Graph attention learns normalized edge weights. GATv2 changes the order of projection and activation to allow query-dependent rankings.

![source and target → edge scores → neighbor softmax → weighted sum](../diagrams/47_gat.svg)

## 2. Mathematical formulation

Score each allowed pair, compare scores within the receiver's neighborhood and weight the projected source features by that local distribution.

| Symbol | Meaning and shape |
|---|---|
| $h_i$ | node column |
| $W$ | shared projection |
| $a$ | scoring vector |
| $N(i)$ | visible neighbors |
| $\ell$ | LeakyReLU |
| $H,A$ | node feature rows and attention weights |
| $W'$ | joint projection for GATv2 |
| $e_{ij}$ | unnormalized pair score |

$$
e_{ij}^{\rm GAT}=\ell(a^\top[Wh_i;Wh_j]),\quad e_{ij}^{\rm v2}=a^\top\ell(W'[h_i;h_j])\tag{1}
$$

Define $A_{ij}$ by the softmax formula below only for $j\in N(i)$. Require at least one neighbor per receiver, adding a self-loop if needed. Stack weights in a sparse matrix $A$ with nonedges zero.

$$
H'=A H W^\top,\quad A_{ij}=\frac{\exp e_{ij}}{\sum_{k\in N(i)}\exp e_{ik}}\tag{2}
$$

In original single-head GAT, split the score before activation into a query scalar plus a neighbor scalar. A strictly increasing activation preserves the neighbor ranking for any query. The vector nonlinearity in GATv2 can break this restriction.

**Key assumptions.** The ranking argument assumes a shared single head with strictly increasing LeakyReLU. Compare only neighbors present for both queries.

## 3. A worked example

Find entry $(1,1)$ of **Messages** by pairing the first row of **Edge weights** with the first column of **Neighbor values**. Predict the output shape first.

![Edge weights times Neighbor values gives Messages.](../diagrams/matrix/47_gat.svg)

$$
\begin{bmatrix}4/5&1/5\\3/10&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\5\end{bmatrix}=\begin{bmatrix}9/5\\19/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (1/5)(5)=9/5$. The two weighted averages are 1.8 and 3.8. This example requires opposite rankings over the same neighbors.

## 4. Can a nonlinear score express closeness?

For scalar query $q$ and key $k$, $-|q-k|=-\operatorname{ReLU}(q-k)-\operatorname{ReLU}(k-q)$. A two-unit projection followed by a nonlinear activation and sum can thus reverse rankings as the query moves.

### Can a query reverse the preferred neighbor?

Take scalar queries $q$ and neighbors $k=0,2$. Let $\ell$ be leaky ReLU with negative slope $a\in(0,1)$. Combine two transformed coordinates.

$$
s(q,k)=-\ell(q-k)-\ell(k-q)=-(1-a)|q-k|.\tag{4}
$$

At query 0 the first neighbor wins. At query 2 the second wins. Placing a learned projection after the vector activation allows this switch.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Head count | attention patterns | limited diversity | high edge storage |

**Strength.** Adapts neighbor weights.

**Limitation.** Learned weights are not causal explanations.

**Time and space.** With width $h$ and $E$ edges, scoring projected pairs and aggregation require $O(Eh)$ work per head and $O(E)$ saved weights.

## 6. Experiment

Move a scalar query across two keys. Compare the weight on the first key for additive and distance-based scoring.

<details>
<summary>Interpret the result</summary>

The original additive rank cannot flip even though probabilities can change. The distance score can cross one half.

</details>

## 7. Problem set

1. Can a nonlinear score express closeness?
2. Find entry $(1,1)$ of **Messages** by pairing the first row of **Edge weights** with the first column of **Neighbor values**. Predict the output shape first.
3. Move a scalar query across two keys. Compare the weight on the first key for additive and distance-based scoring.

[Work through the calculations](../notebooks/47_gat.ipynb) · [GCN](../notes/46_gcn.md) · [Attention Mechanisms](../notes/33_attention.md)

Further reading · [Research paper · arXiv 2105.14491](https://arxiv.org/abs/2105.14491)

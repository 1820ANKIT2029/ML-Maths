# 10.3e · Relational Graph Convolutional Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/14_rgcn.md) · [Lecture](../lectures/14_rgcn.md) · [Notebook](../notebooks/14_rgcn.ipynb)

**Syllabus coverage.** R-GCN

## 1. Should a written-by edge send the same message as a cites edge?

A paper receives author information and citation information through different channels. An R-GCN shares a transformation within each relation type, so neighboring facts can change an entity representation in different ways.

![Relational Graph Convolutional Networks · The two author messages each get half weight. A single incoming citation gets full weight under per-relation averaging.](../diagrams/14_rgcn.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d input rows |
| $A_r$ | receiver-by-sender adjacency for relation r |
| $D_r$ | diagonal incoming counts |
| $W_r,W_0$ | relation and self transformations |
| $V_b$ | shared basis matrices |
| $a_{rb}$ | mixing coefficients |

$$
H'=\sigma\left(HW_0+\sum_rD_r^{-1}A_rHW_r\right)\tag{1}
$$

Each row of $D_r^{-1}A_rH$ averages the incoming neighbors of one type. Give absent types a zero row. Include reverse edges as separate relations when both directions matter. The activation $\sigma$ follows the sum. Full projections become expensive for many rare types.

$$
W_r=\sum_{b=1}^{B}a_{rb}V_b,\qquad \frac{\partial L}{\partial a_{rb}}=\left\langle\nabla_{W_r}L,V_b\right\rangle_F\tag{2}
$$

Let $F_r=D_r^{-1}A_rH$, with reciprocal zero for a missing type, and let $G$ be the derivative of the loss with respect to the preactivation. The term $F_r\,dW_r$ gives $\nabla_{W_r}L=F_r^\top G$. Now substitute $dW_r=\sum_b(V_b\,da_{rb}+a_{rb}\,dV_b)$ into $\sum_r\langle\nabla_{W_r}L,dW_r\rangle_F$. Matching the coefficients gives the displayed entrywise inner product and $\nabla_{V_b}L=\sum_r a_{rb}\nabla_{W_r}L$. These derivatives apply when the loss depends on the bases and coefficients through the relation maps. Keep query edges and their inverses out of the encoder for held-out link prediction.

## 3. A worked example

Multiply **Typed means** by **Neighbor features**. Predict the shape of **Per-type messages** and compute its top-left entry.

![Typed means times Neighbor features gives Per-type messages](../diagrams/matrix/14_rgcn.svg)

$$
\begin{bmatrix}1/2&1/2&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&2\\1&3\end{bmatrix}=\begin{bmatrix}1&1\\1&3\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (1/2)(0) + (0)(1)=1$. The author mean is (1,1) and the citation message is (1,3). With identity author projection, twice-identity citation projection and zero self term, their sum becomes (3,7).

### When does basis sharing save parameters?

Compare R independent square matrices with B basis matrices and R rows of B coefficients. Ignore the self map common to both.

$$
Bd^2+RB<Rd^2\quad\Longleftrightarrow\quad B<\frac{Rd^2}{d^2+R}\tag{4}
$$

With ten relations and four channels, five bases need 130 parameters while ten full matrices need 160. Seven bases would need 182.

## 4. Does adding another author halve the citation signal?

No. Per-relation normalization divides only the author contributions by the new author count.

### What if the same node has no incoming messages?

Only the self transform survives. A bias or learned missing-feature representation can still affect the state.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Basis count | sharing across types | distinct types conflated | little parameter saving |

**Strength.** Rare relations can borrow statistical strength.

**Assumptions and limitations.** Many relation types or high degrees increase cost. An asymmetric encoder alone cannot remove a symmetric decoder's constraint for fixed node vectors.

**Time and space.** For R types and square width d, basis weights use $O(Bd^2+RB)$ space. Full relation-first computation costs $O(Rnd^2+md)$ for m edges.

## 6. Experiment

Vary the citation transformation while keeping author aggregation fixed, then permute within the author group.

<details>
<summary>Worked solution</summary>

Author order should have no effect. The second channel should grow faster with citation gain.

</details>

## 7. Problem set

1. Does adding another author halve the citation signal?
2. What if the same node has no incoming messages?
3. Vary the citation transformation while keeping author aggregation fixed, then permute within the author group.

[Open the problem set](../notebooks/14_rgcn.ipynb) · [Graph Neural Network Families](../notes/07_gnn_families.md) · [DistMult](../notes/13_distmult.md) · [Knowledge Graph Embeddings for Question Answering](../notes/16_kge_qa.md)

Further reading · [RGCN](https://arxiv.org/abs/1703.06103) · [DistMult](https://arxiv.org/abs/1412.6575)

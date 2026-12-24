# 06.7e · GIN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/50_gin.md) · [Full lecture](../lectures/50_gin.md) · [Problem set](../notebooks/50_gin.ipynb)

**Syllabus coverage.** GIN

## 1. Which neighborhoods look identical after aggregation?

A node with one identical neighbor and another with four identical neighbors have the same average neighbor feature.

Graph Isomorphism Networks use sums and a nonlinear update to preserve information about neighborhood multiplicities.

![self features → neighbor sum → weighted self addition → MLP update](../diagrams/50_gin.svg)

## 2. Mathematical formulation

Add the neighbor vectors before applying a shared nonlinear map. Keep track of how many times each vector appears.

| Symbol | Meaning and shape |
|---|---|
| $A$ | adjacency without loops |
| $H$ | node features |
| $\epsilon$ | self-weight adjustment |
| $f$ | shared multilayer map |
| $m_i,N(i)$ | neighbor sum and set of adjacent nodes |

$$
H'=f(((1+\epsilon)I+A)H)\tag{1}
$$

Each row adds neighbor features and a scaled copy of itself. For a finite feature alphabet encode each category with a distinct one-hot row. Summation then returns an exact count vector.

$$
m_i=\sum_{j\in N(i)}e_{c_j}\tag{2}
$$

Here $c_j$ is a category and $e_{c_j}$ its unit vector. Counts determine this discrete multiset. Mean normalization discards total size. General numeric features require an appropriate learned encoding to avoid collisions.

**Key assumptions.** Injective counting here uses one-hot categories from a finite alphabet. A scalar feature sum can collapse distinct multisets.

## 3. A worked example

Find entry $(1,1)$ of **Sum encodings** by pairing the first row of **Neighborhood counts** with the first column of **Category basis**. Predict the output shape first.

![Neighborhood counts times Category basis gives Sum encodings.](../diagrams/matrix/50_gin.svg)

$$
\begin{bmatrix}1&0\\2&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}1&0\\2&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. The two sums differ although their normalized means coincide. This is the contribution from neighbors before adding the center node.

## 4. Does summing raw scalar features guarantee an injective aggregator?

No. The multisets containing 1 and 3 or two copies of 2 both sum to 4. Including a squared feature separates them because their squared sums are 10 and 8.

### When does the root feature disappear into the multiset?

Compare a root of type $a$ with a neighbor of type $b$ to the reverse arrangement. Let their distinct vectors be $u,v$.

$$
[(1+\epsilon)u+v]-[(1+\epsilon)v+u]=\epsilon(u-v).\tag{4}
$$

At zero the inputs to the MLP coincide. A nonzero coefficient resolves this pair, though other multisets still require an expressive encoder.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Self coefficient | center versus neighborhood | center lost | neighbors ignored |

**Strength.** Preserves multiplicity for suitable encodings.

**Limitation.** Even expressive message passing cannot distinguish all nonisomorphic graphs.

**Time and space.** With $E$ edges and $d$ features, summation takes $O(Ed)$ work plus one MLP per node. Node storage is $O(nd)$.

## 6. Experiment

Compare sum and mean for repeated neighbors. Add a squared feature to resolve a scalar sum collision.

<details>
<summary>Interpret the result</summary>

This demonstrates a specific distinction. It does not prove injectivity on unrestricted real-valued inputs.

</details>

## 7. Problem set

1. Does summing raw scalar features guarantee an injective aggregator?
2. Find entry $(1,1)$ of **Sum encodings** by pairing the first row of **Neighborhood counts** with the first column of **Category basis**. Predict the output shape first.
3. Compare sum and mean for repeated neighbors. Add a squared feature to resolve a scalar sum collision.

[Work through the calculations](../notebooks/50_gin.ipynb) · [GCN](../notes/46_gcn.md) · [MPNN](../notes/49_mpnn.md)

Further reading · [Research paper · arXiv 1810.00826](https://arxiv.org/abs/1810.00826)

# 10.1a · DeepWalk

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_deepwalk.md) · [Lecture](../lectures/01_deepwalk.md) · [Notebook](../notebooks/01_deepwalk.ipynb)

**Syllabus coverage.** DeepWalk

## 1. How can a graph supply its own training labels?

Think of a short walk through a city. Places visited close together repeatedly are likely to share a neighborhood. DeepWalk treats node IDs along a random walk as words in a sentence and trains a model to predict nearby IDs. Its learned vectors are useful for node classification when labels are scarce.

![DeepWalk · A walk can reach C through B. A and C may become a training pair without a direct edge. E is another possible second step.](../diagrams/01_deepwalk.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $A,D$ | n by n adjacency and diagonal row-degree matrices |
| $P$ | one-step transition matrix |
| $w$ | context radius |
| $U,V$ | n by d center and context tables |
| $u_i,v_j$ | d-dimensional node vectors as columns |
| $C_{ij}$ | observed pair count |

$$
P=D^{-1}A,\qquad (P^r)_{ij}=\Pr(X_r=j\mid X_0=i),\qquad S=\frac1w\sum_{r=1}^w P^r\tag{1}
$$

Normalize each nonempty adjacency row. Summing over intermediate vertices gives the matrix product for two steps. The matrix S describes a uniformly chosen forward offset in a full window. Finite walks, random windows and using both directions can change the empirical counts C. Restart or skip walks at isolated vertices.

$$
Q=\operatorname{softmax}_{\rm row}(UV^\top),\quad L=-\sum_{ij}C_{ij}\log Q_{ij},\qquad \nabla_U L=[\operatorname{diag}(C\mathbf1)Q-C]V\tag{2}
$$

The full softmax illustrates the prediction objective. For each row the derivative is predicted count minus observed count. Subtract a learning rate times the gradient and update V similarly. Original DeepWalk uses hierarchical softmax to predict context through a binary tree. Use U as node features.

## 3. A worked example

Multiply **Transition P** by **Transition P**. Predict the shape of **Two-step probabilities** and compute its top-left entry.

![Transition P times Transition P gives Two-step probabilities](../diagrams/matrix/01_deepwalk.svg)

$$
\begin{bmatrix}0&1&0\\1/2&0&1/2\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1&0\\1/2&0&1/2\\0&1&0\end{bmatrix}=\begin{bmatrix}1/2&0&1/2\\0&1&0\\1/2&0&1/2\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (1)(1/2) + (0)(0)=1/2$. For the three-node path A–B–C, A must move to B. From there it returns to A or reaches C with equal probability. The zero in the middle of row one follows from parity.

### What distribution would an unrestricted row learn?

Let a center have m positive pair occurrences with counts $c_j$. Minimize its cross-entropy subject to probabilities summing to one. For positive counts differentiate the Lagrangian with multiplier a.

$$
-\frac{c_j}{q_j}+a=0,\quad \sum_jq_j=1\quad\Rightarrow\quad a=m,\quad q_j=c_j/m\tag{4}
$$

For counts 3, 1 and 2 the fitted probabilities are one half, one sixth and one third. Shared low-dimensional embeddings constrain which rows can be matched simultaneously.

## 4. Why are there two embedding tables?

Predicting and being predicted are separate roles. With two tables the score from i to j can differ from the reverse score.

### Can a walk see a different connected component?

Without teleportation every power of P preserves disconnected blocks. A longer context cannot create cross-component observations.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Context radius | distance along a walk | misses shared neighborhoods | locality fades |

**Strength.** Turns unlabeled topology into training pairs.

**Assumptions and limitations.** Node IDs are tied to the training graph. Remove evaluation edges before generating walks for link prediction.

**Time and space.** For M pairs a balanced hierarchical tree costs $O(Md\log n)$ work and $O(nd)$ embedding storage. Row lookup costs $O(d)$.

## 6. Experiment

Compare exact forward probabilities with simulated walks on a three-node path. Fit two small embedding tables to the empirical context distributions using full softmax.

<details>
<summary>Worked solution</summary>

At radius two the first row should approach one quarter, one half and one quarter. Check that the fitted cross-entropy decreases.

</details>

## 7. Problem set

1. Why are there two embedding tables?
2. Can a walk see a different connected component?
3. Compare exact forward probabilities with simulated walks on a three-node path. Fit two small embedding tables to the empirical context distributions using full softmax.

[Open the problem set](../notebooks/01_deepwalk.ipynb) · [node2vec](../notes/02_node2vec.md) · [LINE · Large-scale Information Network Embedding](../notes/03_line.md) · [metapath2vec](../notes/05_metapath2vec.md)

Further reading · [DeepWalk](https://arxiv.org/abs/1403.6652)

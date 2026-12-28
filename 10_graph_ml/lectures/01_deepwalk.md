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

Normalize each nonempty adjacency row. Equation (1) assumes positive row degrees. For a zero-outdegree vertex, one option is to add a self-loop before computing $P$ so its row still sums to one.

### From transitions to expected context counts

Suppose the transition rule is fixed and depends only on the current node. Condition on the vertex reached at step $r$ to obtain

$$
\Pr(X_{r+1}=j\mid X_0=i)
=\sum_k\Pr(X_r=k\mid X_0=i)P_{kj}=(P^{r+1})_{ij}.
$$

Take $m_i$ walks starting at $i$. In each walk, count each of the next $w$ nodes once. The contribution to $C_{ij}$ from one walk is $\sum_{r=1}^w\mathbf1[X_r=j]$. Linearity of expectation gives

$$
\mathbb E[C_{ij}]=m_i\sum_{r=1}^w(P^r)_{ij}=m_iw S_{ij}.
$$

This counts contexts for the starting position only, as in the notebook. Adjacent steps can be dependent. If each walk instead supplies **one** forward position at an independently chosen offset $r$ with probability $\rho_r$, the conditional distribution is $\sum_r\rho_r P^r$. Using truncated windows or backward contexts can change the weights.

### From counts to gradients

Let $Z=UV^\top$ and $N_i=\sum_j C_{ij}$. The negative log likelihood contributed by row $i$ is

$$
L_i=-\sum_j C_{ij}Z_{ij}+N_i\log\sum_k e^{Z_{ik}}.
$$

Differentiation gives $\partial L_i/\partial Z_{ij}=N_iQ_{ij}-C_{ij}$. Write $E=\operatorname{diag}(C\mathbf1)Q-C$. Each row of $E$ sums to zero. A change in $u_i$ affects every $Z_{ij}$ through $v_j$, so its gradient is $\sum_j E_{ij}v_j$.

$$
Q=\operatorname{softmax}_{\rm row}(UV^\top),\quad L=-\sum_{ij}C_{ij}\log Q_{ij},\qquad \nabla_U L=[\operatorname{diag}(C\mathbf1)Q-C]V\tag{2}
$$

The other table receives $\nabla_V L=E^\top U$. Compute both gradients before changing either table. The notebook divides each row of counts by its total and then averages across centers. For three equally weighted centers its score gradient is $(Q-\text{observed})/3$. With uneven counts, weighting each center equally and weighting each pair equally can give different fits. Original DeepWalk uses hierarchical softmax to predict context through a binary tree.

## 3. A worked example

On the path A–B–C, A and C have no direct edge. What fraction of the contexts of A should be C if we count offsets one and two equally?

![Transition P times Transition P gives Two-step probabilities](../diagrams/matrix/01_deepwalk.svg)

$$
\begin{bmatrix}0&1&0\\1/2&0&1/2\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1&0\\1/2&0&1/2\\0&1&0\end{bmatrix}=\begin{bmatrix}1/2&0&1/2\\0&1&0\\1/2&0&1/2\end{bmatrix}\tag{3}
$$

A must move to B, which moves to C with probability $1/2$. Thus $P_{AC}=0$ and $(P^2)_{AC}=1/2$. The expected fraction is $S_{AC}=(0+1/2)/2=1/4$. For 3,000 starts and two offsets, the expected count of C is $6{,}000/4=1{,}500$.

### Hold out an edge before walking

Suppose the original graph is the triangle A–B–C–A. Reserve the undirected edge A–C for evaluation. If walks are generated on the full triangle, then $P_{AC}=1/2$ and the two-step path through B has probability $(1/2)(1/2)=1/4$. This gives $S_{AC}=3/8$, a different training distribution. Hiding the edge after sampling leaves information about it in the generated pairs.

Delete both orientations from the adjacency matrix, recompute the degrees, then sample on the path. An A–C context generated through B remains valid evidence. Deleting **every** A–C pair after walking would also discard that indirect evidence and leave the wrong transition probabilities for other pairs.

### What distribution would an unrestricted row learn?

Let a center have m positive pair occurrences with counts $c_j$. Minimize its cross-entropy subject to probabilities summing to one. For positive counts differentiate the Lagrangian with multiplier a.

$$
-\frac{c_j}{q_j}+a=0,\quad \sum_jq_j=1\quad\Rightarrow\quad a=m,\quad q_j=c_j/m\tag{4}
$$

Any mass on a zero-count category could be moved to a positive-count category to strictly reduce the loss. On the remaining simplex the Hessian is diagonal with entries $c_j/q_j^2>0$, so the stationary point is the unique minimum. For counts 3, 1 and 2 the fitted probabilities are one half, one sixth and one third. A softmax with finite logits can only approach such a boundary solution. Shared low-dimensional embeddings further constrain which rows can be matched simultaneously.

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

1. On the three-node path, choose offsets one and two with probabilities $3/4$ and $1/4$. Derive all three rows of the context distribution, then adapt the simulation to test one prediction you made before running it.
2. Use a four-node cycle. Reserve one edge, recompute the transition matrix and compare the endpoint context probability with that from walks on the full graph at offsets one, two and three. Which differences does parity explain?
3. Give one center ten times as many walks as the others. Derive the score gradient under equal-center and equal-pair weighting. Check an off-diagonal derivative with central differences before fitting a one-dimensional embedding under each objective.

[Open the problem set](../notebooks/01_deepwalk.ipynb) · [node2vec](../notes/02_node2vec.md) · [LINE · Large-scale Information Network Embedding](../notes/03_line.md) · [metapath2vec](../notes/05_metapath2vec.md)

Further reading · [DeepWalk](https://arxiv.org/abs/1403.6652)

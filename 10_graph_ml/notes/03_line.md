# 10.1c · LINE · Large-scale Information Network Embedding

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_line.md) · [Lecture](../lectures/03_line.md) · [Notebook](../notebooks/03_line.ipynb)

### 1. The Big Picture (What & Why)

**Can two nodes be similar even when they have no direct link?**

Two readers can follow the same writers without following one another. LINE distinguishes direct edge strength from similarity of outgoing neighbor distributions. This distinction helps when representing large weighted networks.

### 2. How It Works (Intuition & Algorithm)

~~~text
Sample edges by weight
      |
      v
Fit direct affinities and conditional context distributions separately
      |
      v
Combine normalized embeddings for downstream tasks
~~~

### 3. Visual / Diagram

![LINE · Large-scale Information Network Embedding · A and B both point to C and D. Their context distributions coincide for equal weights even though A and B share no edge.](../diagrams/03_line.svg)

A and B both point to C and D. Their context distributions coincide for equal weights even though A and B share no edge.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $W$ | nonnegative n by n edge-weight matrix |
| $d_i$ | outgoing weight of i |
| $u_i,v_j$ | source and context vectors |
| $U,V$ | tables of source and context rows |
| $\sigma$ | logistic sigmoid |
| $Q$ | predicted context probabilities |

$$
L_1=-\sum_{ij}W_{ij}\log\sigma(u_i^\top u_j),\qquad Q=\operatorname{softmax}_{\rm row}(UV^\top),\quad L_2=-\sum_{ij}W_{ij}\log Q_{ij}\tag{1}
$$

The first-order positive-edge term uses a symmetric score. Without competing negatives or constraints all positive scores could grow together. Practical negative sampling contrasts observed edges with noise. For second order compare each nonempty empirical row $P_{ij}=W_{ij}/d_i$ to Q, with $d_i=\sum_jW_{ij}$.

$$
\sum_i d_i\,\mathrm{KL}(P_i\|Q_i)=L_2+\sum_{ij}W_{ij}\log P_{ij},\qquad \nabla_U L_2=(\operatorname{diag}(d)Q-W)V\tag{2}
$$

For $d_i>0$, expand $d_iP_{ij}\log(P_{ij}/Q_{ij})$ using $d_iP_{ij}=W_{ij}$. The first log term is constant and zero counts contribute zero. With $s_{ij}=u_i^\top v_j$, the row loss is $-\sum_jW_{ij}s_{ij}+d_i\log\sum_k e^{s_{ik}}$. Its logit derivative is $d_iQ_{ij}-W_{ij}$, also zero for empty rows. Multiplying by the context table gives the source gradient.

Sample $(i,j)$ with probability $W_{ij}/T$ where $T=\sum_{ij} W_{ij}>0$. The expected gradient of $-\log Q_{ij}$ is $\nabla L_2/T$. Weighting that step by $W_{ij}$ again would count the weight twice.

#### Worked example

Multiply **Inverse degrees** by **Outgoing weights**. Predict the shape of **Context probabilities** and compute its top-left entry.

![Inverse degrees times Outgoing weights gives Context probabilities](../diagrams/matrix/03_line.svg)

$$
\begin{bmatrix}1/4&0\\0&1/8\end{bmatrix}\quad\times\quad\begin{bmatrix}3&1\\6&2\end{bmatrix}=\begin{bmatrix}3/4&1/4\\3/4&1/4\end{bmatrix}\tag{3}
$$

The first entry is $(1/4)(3) + (0)(6)=3/4$. Both rows reduce to (0.75, 0.25). The second source supplies twice the total weight in the loss even though its relative preference matches the first.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Negatives per edge | contrast with background nodes | poor discrimination | higher training cost |

**Strength.** Separates direct ties from shared interests.

**Assumptions and limitations.** Popular context nodes can dominate. Zero-degree rows need special handling.

**Time and space.** For M updates, k negatives and width d, sampled training costs $O(M(k+1)d)$ time plus $O(nd)$ vector storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit two unconstrained logit rows using weighted cross-entropy and compare their probabilities with the target rows.

**Sanity check.** Both rows should approach the same proportions. The high-weight row has a larger initial gradient.

[Open the problem set](../notebooks/03_line.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is second-order proximity the same as two-step reachability?**

<details>
<summary>Worked solution</summary>

No. Two sources can point to the same sink without any directed path between them. Second order here compares neighbor distributions.

</details>

**Related topics.** [DeepWalk](../notes/01_deepwalk.md) · [SDNE · Structural Deep Network Embedding](../notes/04_sdne.md)

Further reading · [LINE](https://arxiv.org/abs/1503.03578)

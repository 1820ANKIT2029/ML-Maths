# 10.4a · GraphRNN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/18_graphrnn.md) · [Lecture](../lectures/18_graphrnn.md) · [Notebook](../notebooks/18_graphrnn.ipynb)

### 1. The Big Picture (What & Why)

**How can a sequence model generate a graph with a variable number of nodes?**

Imagine adding people to a group one at a time. Each arrival needs a list of connections to people already present. GraphRNN uses a recurrent state for the graph so far and another recurrent process for those binary edge decisions.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose an ordering and serialize the lower triangle
      |
      v
Predict edges to earlier nodes one at a time
      |
      v
Append the row and continue until termination
~~~

### 3. Visual / Diagram

![GraphRNN · At step four, three bits describe the possible links back to nodes one, two and three. Each undirected edge is recorded once.](../diagrams/18_graphrnn.svg)

At step four, three bits describe the possible links back to nodes one, two and three. Each undirected edge is recorded once.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $A$ | symmetric binary adjacency without loops |
| $\pi$ | vertex order |
| $s_i$ | row of i minus one earlier-edge indicators |
| $s_{<i}$ | previous rows |
| $p_{ij}$ | conditional probability of an edge |
| $N$ | node count |

$$
s_i=(A_{i1},\ldots,A_{i,i-1}),\qquad p(A^\pi\mid N)=\prod_{i=2}^N\prod_{j=1}^{i-1}p(s_{ij}\mid s_{<i},s_{i,<j},N)\tag{1}
$$

Here indices refer to the ordered graph. The chain rule gives the factorization for fixed size. A graph recurrent state summarizes completed rows and initializes the edge decoder. During training feed true previous bits. During generation sample them. Variable-size generation also needs a termination convention.

$$
A^\pi=L+L^\top,\qquad \mathcal L=-\sum_{i>j}\left[s_{ij}\log p_{ij}+(1-s_{ij})\log(1-p_{ij})\right]\tag{2}
$$

L is the strict lower triangle. Each sigmoid logit has loss derivative $p_{ij}-s_{ij}$. Backpropagate through both recurrences. Breadth-first orderings limit long backward connections on many graphs and reduce the number of orderings seen in training. For an unlabeled graph sum the model probabilities over its **distinct** ordered adjacency matrices. Permutations that preserve the adjacency produce identical outcomes. For example, the three-node path has six vertex orders but only three matrices, one per position of the middle vertex. Counting every order would double the mass.

#### Worked example

Multiply **Prior-node selector** by **Earlier states**. Predict the shape of **Linked states** and compute its top-left entry.

![Prior-node selector times Earlier states gives Linked states](../diagrams/matrix/18_graphrnn.svg)

$$
\begin{bmatrix}1&0&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}=\begin{bmatrix}1&0\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0) + (0)(1)=1$. The new edge row (1,0,1) selects nodes one and three. Stacking their individual states yields the displayed matrix. Summing its rows gives (2,1) for a possible neighborhood summary.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Backward window | earlier nodes considered | long links impossible | many sequential decisions |

**Strength.** Can condition one new edge on preceding edge outcomes.

**Assumptions and limitations.** The ordering changes the learning problem. A zero row means no edges to earlier nodes. Later nodes may still attach, so a stop rule must be explicit.

**Time and space.** Full generation uses $O(N^2)$ bit decisions and adjacency space. A backward width w reduces the bit count to $O(Nw)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Serialize a graph, recover the symmetric adjacency and repeat under a different vertex order. Compare the effect of truncating backward links.

**Sanity check.** Full rows should recover all edges. Truncation can remove true links.

[Open the problem set](../notebooks/18_graphrnn.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why not enter both triangles as separate targets?**

<details>
<summary>Worked solution</summary>

They encode the same undirected fact. Independent predictions could disagree. Reflecting one triangle enforces symmetry.

</details>

**Related topics.** [GRAN · Graph Recurrent Attention Networks](../notes/19_gran.md) · [DiGress · Discrete Graph Diffusion](../notes/23_digress.md)

Further reading · [GraphRNN](https://arxiv.org/abs/1802.08773)

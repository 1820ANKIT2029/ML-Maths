# 11.4f · Factor Graphs and Belief Propagation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/28_belief_propagation.md) · [Lecture](../lectures/28_belief_propagation.md) · [Notebook](../notebooks/28_belief_propagation.ipynb)

### 1. The Big Picture (What & Why)

**How can we sum over many hidden variables without enumerating every possible assignment?**

A factor graph puts variables and local functions in separate nodes. Belief propagation (BP) sends a summary of each branch toward its neighbor. On a tree, removing an edge separates the graph, so a branch's information can be reused exactly.

### 2. How It Works (Intuition & Algorithm)

~~~text
Factor the joint distribution into local functions
      |
      v
Pass products from variables and marginalized sums from factors
      |
      v
Collect incoming messages and normalize each belief
~~~

### 3. Visual / Diagram

![Factor Graphs and Belief Propagation · Variables X, Y and Z are connected through pairwise factors. After the two branches send their messages, Y multiplies them with its own local evidence.](../diagrams/28_belief_propagation.svg)

Variables X, Y and Z are connected through pairwise factors. After the two branches send their messages, Y multiplies them with its own local evidence.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x_i$ | discrete variable |
| $f_a$ | nonnegative factor indexed by a |
| $N(i),N(a)$ | neighbor sets in the bipartite graph |
| $m$ | vector of nonnegative message entries |
| $b_i$ | normalized belief |
| $Z$ | global partition function |

$$
p(x)=Z^{-1}\prod_a f_a(x_{N(a)}),\qquad m_{i\to a}(x_i)=\prod_{c\in N(i)\setminus\{a\}}m_{c\to i}(x_i)\tag{1}
$$

Every variable-to-factor message combines independent branch contributions at a fixed variable value. Exclude the recipient to avoid immediately returning its own evidence. A leaf sends the empty product one unless a unary factor supplies local evidence.

$$
m_{a\to i}(x_i)=\sum_{x_{N(a)\setminus\{i\}}} f_a(x_{N(a)})\prod_{j\in N(a)\setminus\{i\}}m_{j\to a}(x_j),\quad b_i(x_i)\propto\prod_{a\in N(i)}m_{a\to i}(x_i)\tag{2}
$$

For a pairwise table F with receiving values in rows and sending values in columns, the factor message is the matrix product $Fm$. On a tree an inward pass and an outward pass compute all marginals. Normalize messages to avoid underflow, tracking scale factors separately if the partition function is required.

#### Worked example

Multiply **Pair factor** by **Incoming evidence**. Predict the shape of **Outgoing message** and compute its top-left entry.

![Pair factor times Incoming evidence gives Outgoing message](../diagrams/matrix/28_belief_propagation.svg)

$$
\begin{bmatrix}3&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}7\\4\end{bmatrix}\tag{3}
$$

The first entry is $(3)(2) + (1)(1)=7$. The factor sends (7,4). Another branch sends (1,2) to the same variable. Entrywise multiplication gives (7,8) and the normalized belief is (7/15,8/15).

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Factor arity | number of variables coupled locally | interactions excluded | large factor tables |

**Strength.** Tree inference reuses partial sums exactly.

**Assumptions and limitations.** A cycle can send information back to its origin. An all-zero message can indicate contradictory evidence.

**Time and space.** On a pairwise tree with E edges and K states the two passes cost $O(EK^2)$ work and $O(EK)$ message storage. A dense r-way table has $K^r$ entries.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute a three-variable marginal with two incoming messages and compare with exact summation of the full joint tensor.

**Sanity check.** Both normalized vectors must equal (7/15,8/15). Rescaling one branch should have no effect.

[Open the problem set](../notebooks/28_belief_propagation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does multiplying one message by a positive constant change a marginal?**

<details>
<summary>Worked solution</summary>

No. The factor cancels on normalization. The absolute scale still matters for computing the partition function.

</details>

**Related topics.** [Markov Random Fields](../notes/24_markov_random_fields.md) · [Hidden Markov Models](../notes/26_hmm.md) · [Loopy Belief Propagation](../notes/30_loopy_bp.md)

Further reading · [BP](https://people.csail.mit.edu/jrennie/papers/other/kschischang-sumproduct-01.pdf)

# 11.4f · Factor Graphs and Belief Propagation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/28_belief_propagation.md) · [Lecture](../lectures/28_belief_propagation.md) · [Notebook](../notebooks/28_belief_propagation.ipynb)

**Syllabus coverage.** Factor Graphs & Belief Propagation

## 1. How can we sum over many hidden variables without enumerating every possible assignment?

A factor graph puts variables and local functions in separate nodes. Belief propagation (BP) sends a summary of each branch toward its neighbor. On a tree, removing an edge separates the graph, so a branch's information can be reused exactly.

![Factor Graphs and Belief Propagation · Variables X, Y and Z are connected through pairwise factors. After the two branches send their messages, Y multiplies them with its own local evidence.](../diagrams/28_belief_propagation.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Pair factor** by **Incoming evidence**. Predict the shape of **Outgoing message** and compute its top-left entry.

![Pair factor times Incoming evidence gives Outgoing message](../diagrams/matrix/28_belief_propagation.svg)

$$
\begin{bmatrix}3&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}7\\4\end{bmatrix}\tag{3}
$$

The first entry is $(3)(2) + (1)(1)=7$. The factor sends (7,4). Another branch sends (1,2) to the same variable. Entrywise multiplication gives (7,8) and the normalized belief is (7/15,8/15).

### How much computation can elimination save on a chain?

For three K-state variables with edge tables F and G and endpoint evidence u and v, fix the middle value j. Distribute the sums over independent endpoints.

$$
\sum_{i,k}u_i F_{ij}G_{jk}v_k=\left(\sum_i u_iF_{ij}\right)\left(\sum_kG_{jk}v_k\right)\tag{4}
$$

For all j, two matrix-vector products take quadratic time. Enumerating every triple takes cubic time. The separation of the branches is the reason the factorization works.

## 4. Does multiplying one message by a positive constant change a marginal?

No. The factor cancels on normalization. The absolute scale still matters for computing the partition function.

### What happens if sum is replaced by max?

Max-product computes best assignment scores on a tree. Save maximizing choices to recover a consistent joint assignment.

### Why no factor is counted twice on a tree

Assume nonnegative factors with finite positive total mass. Remove an edge between variable $i$ and factor $a$. On either side, hold $x_i$ fixed and sum the product of that side's factors over all other variables on that side. This is the unnormalized message across the edge. A variable leaf contributes one and a unary factor contributes its table. Inductively, smaller branches at a variable have disjoint factors and variables once the boundary value is fixed, so their contributions multiply. At a factor, multiply by its table and sum over the other adjacent variables. This gives exactly the two recursions. Joining all branches at a root therefore gives the unnormalized marginal. On a cycle the cut need not disconnect the branches.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Factor arity | number of variables coupled locally | interactions excluded | large factor tables |

**Strength.** Tree inference reuses partial sums exactly.

**Assumptions and limitations.** A cycle can send information back to its origin. An all-zero message can indicate contradictory evidence.

**Time and space.** On a pairwise tree with E edges and K states the two passes cost $O(EK^2)$ work and $O(EK)$ message storage. A dense r-way table has $K^r$ entries.

## 6. Experiment

Compute a three-variable marginal with two incoming messages and compare with exact summation of the full joint tensor.

<details>
<summary>Worked solution</summary>

Both normalized vectors must equal (7/15,8/15). Rescaling one branch should have no effect.

</details>

## 7. Problem set

1. Does multiplying one message by a positive constant change a marginal?
2. What happens if sum is replaced by max?
3. Compute a three-variable marginal with two incoming messages and compare with exact summation of the full joint tensor.

[Open the problem set](../notebooks/28_belief_propagation.ipynb) · [Markov Random Fields](../notes/24_markov_random_fields.md) · [Hidden Markov Models](../notes/26_hmm.md) · [Loopy Belief Propagation](../notes/30_loopy_bp.md)

Further reading · [BP](https://people.csail.mit.edu/jrennie/papers/other/kschischang-sumproduct-01.pdf)

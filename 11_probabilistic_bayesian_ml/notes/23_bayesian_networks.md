# 11.4a · Bayesian Networks and Structure Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/23_bayesian_networks.md) · [Lecture](../lectures/23_bayesian_networks.md) · [Notebook](../notebooks/23_bayesian_networks.ipynb)

### 1. The Big Picture (What & Why)

**How can local conditional probabilities describe a whole joint distribution?**

A Bayesian network represents random variables as nodes of a directed acyclic graph (DAG). Each variable has a conditional distribution given its parents. The graph tells us which conditional independences to use, so we can learn smaller tables instead of one table over every possible configuration.

### 2. How It Works (Intuition & Algorithm)

~~~text
Specify candidate parent sets and reject cycles
      |
      v
Fit local conditional distributions and penalize extra parameters
      |
      v
Condition on evidence and marginalize hidden variables
~~~

### 3. Visual / Diagram

![Bayesian Networks and Structure Learning · Rain and a sprinkler can independently cause wet grass. Observing wet grass can make the two causes dependent even when they were initially independent.](../diagrams/23_bayesian_networks.svg)

Rain and a sprinkler can independently cause wet grass. Observing wet grass can make the two causes dependent even when they were initially independent.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X_i$ | variable at node i |
| $\mathrm{pa}(i)$ | parent set |
| $G$ | candidate DAG |
| $D$ | n independent records |
| $k_G$ | free parameter count |
| $T$ | conditional probability matrix with parent configurations as rows |
| $u$ | parent configuration probabilities |

$$
p(x_1,\ldots,x_d\mid G)=\prod_{i=1}^d p(x_i\mid x_{\mathrm{pa}(i)}),\qquad p_{\rm child}=T^\top u\tag{1}
$$

Apply the chain rule in topological order. The local Markov assumption removes earlier nonparents once the parents are known. Estimate each discrete row by normalized counts, optionally smoothed by Dirichlet pseudocounts. For structure learning score valid edge additions, deletions and reversals.

$$
\operatorname{BIC}(G)=\log p(D\mid\hat\theta_G,G)-\tfrac12 k_G\log n,\qquad k_G=\sum_i(r_i-1)\prod_{j\in\mathrm{pa}(i)}r_j\tag{2}
$$

Here $r_i$ counts states and $\hat\theta_G$ denotes fitted maximum likelihood parameters. Each conditional row has one normalization constraint. This higher-is-better Bayesian information criterion rewards likelihood gains while charging for extra rows. Observationally equivalent DAGs can encode identical independence patterns. Causal interpretation requires additional assumptions.

#### Worked example

Multiply **Dry and wet probabilities** by **Parent probabilities**. Predict the shape of **Outcome probabilities** and compute its top-left entry.

![Dry and wet probabilities times Parent probabilities gives Outcome probabilities](../diagrams/matrix/23_bayesian_networks.svg)

$$
\begin{bmatrix}1&1/5&1/10&0\\0&4/5&9/10&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/4\\1/4\\1/4\\1/4\end{bmatrix}=\begin{bmatrix}13/40\\27/40\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/4) + (1/5)(1/4) + (1/10)(1/4) + (0)(1/4)=13/40$. The four columns are neither cause, spray only, rain only and both. The probability of wet grass is 0.675. Among wet cases the probability of both causes is $0.25/0.675=10/27$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Parent limit | local model complexity | missed dependencies | sparse conditional tables |

**Strength.** Factorization enables local estimation and interpretable independences.

**Assumptions and limitations.** Hidden causes and equivalent structures limit discovery. Average likelihood alone favors unnecessarily complex graphs.

**Time and space.** For complete data and bounded parent count, counting costs $O(nd)$ and storage scales with conditional table size. Exact inference can be exponential in treewidth.

### 6. Practical Checks & Companion Notebook

**Experiment.** Condition two independent causes on an observed effect and compare their joint table with the product of its updated marginals.

**Sanity check.** The original joint table factors. The conditional table should differ from its independent reconstruction.

[Open the problem set](../notebooks/23_bayesian_networks.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does conditioning always reduce dependence?**

<details>
<summary>Worked solution</summary>

No. Conditioning on a collider or its descendant can open an otherwise blocked path. A chain or common-cause path behaves differently.

</details>

**Related topics.** [Markov Random Fields](../notes/24_markov_random_fields.md) · [Dynamic Bayesian Networks](../notes/27_dynamic_bayesian_networks.md) · [Factor Graphs and Belief Propagation](../notes/28_belief_propagation.md)

Further reading · [PGM](https://www.cs.ubc.ca/~murphyk/Bayes/bnintro.html) · [CS229](https://github.com/maxim5/cs229-2018-autumn)

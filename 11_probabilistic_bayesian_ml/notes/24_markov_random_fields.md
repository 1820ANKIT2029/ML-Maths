# 11.4b · Markov Random Fields

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/24_markov_random_fields.md) · [Lecture](../lectures/24_markov_random_fields.md) · [Notebook](../notebooks/24_markov_random_fields.ipynb)

### 1. The Big Picture (What & Why)

**How can neighboring labels reinforce each other without choosing a causal direction?**

A Markov random field (MRF) describes an undirected network of variables using nonnegative compatibility functions. In a noisy image, a pixel can have local evidence for one label and a preference to agree with adjacent pixels. The model balances these signals jointly.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose local evidence and pairwise potentials
      |
      v
Multiply factors and normalize over all assignments
      |
      v
Compute marginals or a most probable labeling
~~~

### 3. Visual / Diagram

![Markov Random Fields · In this chain the end variables are independent given the middle one. Without that observation the middle node can transmit dependence.](../diagrams/24_markov_random_fields.svg)

In this chain the end variables are independent given the middle one. Without that observation the middle node can transmit dependence.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x$ | vector of n binary spins taking values minus or plus one |
| $h$ | local field column |
| $J$ | symmetric n by n coupling with zero diagonal |
| $Z$ | partition function |
| $E_p$ | expectation under the fitted joint distribution |

$$
p(x)=Z^{-1}\exp(h^\top x+\tfrac12 x^\top Jx),\quad Z=\sum_{x\in\{-1,1\}^n}\exp(h^\top x+\tfrac12x^\top Jx)\tag{1}
$$

Each off-diagonal interaction appears twice in the quadratic form. The half removes double counting. Positive couplings favor alignment. Holding all other spins fixed, terms independent of one spin cancel from its conditional odds.

$$
p(x_i=1\mid x_{-i})=\sigma\left(2h_i+2\sum_jJ_{ij}x_j\right),\qquad \nabla_h\log p(x)=x-E_p[X]\tag{2}
$$

The score difference between plus and minus gives the factor two. Differentiating the log partition gives the model expectation. Gradient ascent matches moments, but computing this expectation exactly can be difficult. Local conditionals support Gibbs sampling or pseudolikelihood estimation.

#### Worked example

Multiply **Couplings** by **Spin vector**. Predict the shape of **Neighbor fields** and compute its top-left entry.

![Couplings times Spin vector gives Neighbor fields](../diagrams/matrix/24_markov_random_fields.svg)

$$
\begin{bmatrix}0&1&0\\1&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\\1\end{bmatrix}=\begin{bmatrix}-1\\2\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(-1) + (0)(1)=-1$. The middle field equals two. With zero local bias, the conditional chance of a positive middle spin is $\sigma(4)\approx0.982$. Both neighbors favor switching it.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Coupling strength | preference for agreement | ignores useful context | smooths genuine boundaries |

**Strength.** Symmetric dependencies are natural to express.

**Assumptions and limitations.** Strong interactions can make local samplers mix slowly. A partition function couples the parameters globally.

**Time and space.** For m stored edges, one sparse configuration score costs $O(n+m)$ time and storage. Naive exact binary enumeration visits $2^n$ assignments.

### 6. Practical Checks & Companion Notebook

**Experiment.** Enumerate the eight states of a three-spin chain. Compare the conditional middle-spin probability from exact summation with the local formula.

**Sanity check.** The two computations should agree, even while the unconditional marginal stays one half.

[Open the problem set](../notebooks/24_markov_random_fields.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Must a potential sum to one?**

<details>
<summary>Worked solution</summary>

No. It is a relative weight. The partition function normalizes the product across all configurations.

</details>

**Related topics.** [Bayesian Networks and Structure Learning](../notes/23_bayesian_networks.md) · [Conditional Random Fields](../notes/25_crf.md) · [Loopy Belief Propagation](../notes/30_loopy_bp.md)

Further reading · [MRF](https://www.cs.cmu.edu/~aarti/Class/10702_Spring11/graphical_model.pdf) · [BP](https://people.csail.mit.edu/jrennie/papers/other/kschischang-sumproduct-01.pdf)

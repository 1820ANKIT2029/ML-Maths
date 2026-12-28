# 11.4b · Markov Random Fields

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/24_markov_random_fields.md) · [Lecture](../lectures/24_markov_random_fields.md) · [Notebook](../notebooks/24_markov_random_fields.ipynb)

**Syllabus coverage.** MRFs

## 1. How can neighboring labels reinforce each other without choosing a causal direction?

A Markov random field (MRF) describes an undirected network of variables using nonnegative compatibility functions. In a noisy image, a pixel can have local evidence for one label and a preference to agree with adjacent pixels. The model balances these signals jointly.

![Markov Random Fields · In this chain the end variables are independent given the middle one. Without that observation the middle node can transmit dependence.](../diagrams/24_markov_random_fields.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Couplings** by **Spin vector**. Predict the shape of **Neighbor fields** and compute its top-left entry.

![Couplings times Spin vector gives Neighbor fields](../diagrams/matrix/24_markov_random_fields.svg)

$$
\begin{bmatrix}0&1&0\\1&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\\1\end{bmatrix}=\begin{bmatrix}-1\\2\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(-1) + (0)(1)=-1$. The middle field equals two. With zero local bias, the conditional chance of a positive middle spin is $\sigma(4)\approx0.982$. Both neighbors favor switching it.

### Why is the conditional logit twice the field?

Collect the terms involving spin i as $x_i a_i$ where $a_i=h_i+\sum_jJ_{ij}x_j$. The rest cancel between alternatives.

$$
P(x_i=1\mid x_{-i})=\frac{e^{a_i}}{e^{a_i}+e^{-a_i}}=\frac1{1+e^{-2a_i}}\tag{4}
$$

For opposite neighbors and equal coupling the neighbor terms cancel. With zero local field the conditional probability becomes one half.

## 4. Must a potential sum to one?

No. It is a relative weight. The partition function normalizes the product across all configurations.

### Can all marginal probabilities equal one half while neighboring spins are dependent?

Yes. With zero fields every configuration and its sign reversal have equal mass. Positive coupling still makes aligned states more common.

### Differentiate the finite sum

Write $s(x)=h^\top x+x^\top Jx/2$. Then
$$
\partial_{h_i}\log Z=\frac{\sum_x x_i e^{s(x)}}{\sum_x e^{s(x)}}=E_p[X_i].
$$
Subtract this derivative from $\partial_{h_i}s(x)=x_i$. An unpenalized finite stationary point therefore matches the empirical and model means. A finite stationary point need not exist, for example when every observation of a single uncoupled spin is positive.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Coupling strength | preference for agreement | ignores useful context | smooths genuine boundaries |

**Strength.** Symmetric dependencies are natural to express.

**Assumptions and limitations.** Strong interactions can make local samplers mix slowly. A partition function couples the parameters globally.

**Time and space.** For m stored edges, one sparse configuration score costs $O(n+m)$ time and storage. Naive exact binary enumeration visits $2^n$ assignments.

## 6. Experiment

Enumerate the eight states of a three-spin chain. Compare the conditional middle-spin probability from exact summation with the local formula.

<details>
<summary>Worked solution</summary>

The two computations should agree, even while the unconditional marginal stays one half.

</details>

## 7. Problem set

1. Must a potential sum to one?
2. Can all marginal probabilities equal one half while neighboring spins are dependent?
3. Enumerate the eight states of a three-spin chain. Compare the conditional middle-spin probability from exact summation with the local formula.

[Open the problem set](../notebooks/24_markov_random_fields.ipynb) · [Bayesian Networks and Structure Learning](../notes/23_bayesian_networks.md) · [Conditional Random Fields](../notes/25_crf.md) · [Loopy Belief Propagation](../notes/30_loopy_bp.md)

Further reading · [MRF](https://www.cs.cmu.edu/~aarti/Class/10702_Spring11/graphical_model.pdf) · [BP](https://people.csail.mit.edu/jrennie/papers/other/kschischang-sumproduct-01.pdf)

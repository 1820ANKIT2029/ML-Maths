# 10.4b · GRAN · Graph Recurrent Attention Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/19_gran.md) · [Lecture](../lectures/19_gran.md) · [Notebook](../notebooks/19_gran.ipynb)

**Syllabus coverage.** GRAN

## 1. How can a generator predict several edges at once without losing all their dependence?

GRAN generates blocks of adjacency rows. A shared random choice within a block can encourage several edges to appear together. This is useful for graph generation when edge-by-edge decoding becomes expensive.

![GRAN · Graph Recurrent Attention Networks · C and D arrive together. The dashed links share a mixture component. Their marginal probabilities alone do not specify how often they occur together.](../diagrams/19_gran.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $b$ | block of candidate binary edges |
| $e$ | edge index within the block |
| $K$ | component count |
| $\pi_k$ | mixture probability from partial graph |
| $P_{ke}$ | edge probability in component k |
| $x$ | binary edge column |

$$
p(b\mid G_{\rm past})=\sum_{k=1}^K\pi_k\prod_e P_{ke}^{x_e}(1-P_{ke})^{1-x_e}\tag{1}
$$

A graph neural network exchanges messages over the known and candidate edges. Attention gates their importance. Normalize mixture logits by softmax and edge logits by sigmoid. Conditional independence holds inside a component. Summing over the shared component generally makes edges dependent.

$$
\mu=P^\top\pi,\quad \operatorname{Cov}(x_e,x_f)=\left[P^\top\operatorname{diag}(\pi)P-\mu\mu^\top\right]_{ef},\quad e\ne f\tag{2}
$$

Take the expectation of each conditional product and subtract the product of marginal means. For a diagonal entry use $\mu_e(1-\mu_e)$. Minimize the negative log of the block likelihood using log-sum-exp and backpropagation. Compute successive blocks conditioned on committed edges.

## 3. A worked example

Multiply **Component probabilities** by **Mixture weights**. Predict the shape of **Edge marginals** and compute its top-left entry.

![Component probabilities times Mixture weights gives Edge marginals](../diagrams/matrix/19_gran.svg)

$$
\begin{bmatrix}9/10&1/10\\4/5&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}1/2\\1/2\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(1/2) + (1/10)(1/2)=1/2$. Here the left matrix is the transpose of P. Both edges have probability one half. Their joint probability is $(0.9\cdot0.8+0.1\cdot0.2)/2=0.37$, giving covariance 0.12.

### How does training assign credit to components?

Let $p_k(b)$ be the product likelihood of the observed block under k. Apply Bayes' rule to the component index.

$$
r_k=\frac{\pi_kp_k(b)}{\sum_j\pi_jp_j(b)},\qquad \frac{\partial(-\log p(b))}{\partial a_k}=\pi_k-r_k\tag{4}
$$

Here $a$ denotes softmax mixture logits. Holding the component likelihoods fixed, write $-\log p(b)=\log\sum_j e^{a_j}-\log\sum_j e^{a_j}p_j(b)$. The two log-sum derivatives give $\pi_k$ and $r_k$ respectively. For a component edge logit $u_{ke}$ with $P_{ke}=\sigma(u_{ke})$, the same derivative gives $-r_k\,\partial\log p_k(b)/\partial u_{ke}=r_k(P_{ke}-x_e)$. For two present edges in the example the first responsibility is $0.36/0.37$. A minimizing step increases its logit.

## 4. Why not draw a new component for every edge?

Independent component draws erase the intended common cause and yield the product of marginal probabilities.

### What is the single-component limit?

Given the past, all distinct edge indicators in that block are independent. Their probabilities can still depend on earlier blocks.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Components K | shared dependence | weak joint patterns | costly underused components |

**Strength.** Parallel edge sampling within a block shortens the sequential chain.

**Assumptions and limitations.** Node ordering and block boundaries matter. Larger blocks can require a richer mixture.

**Time and space.** For m candidate edges the output and likelihood take $O(Km)$ time and storage beyond message passing.

## 6. Experiment

Simulate shared and independent component draws with the same marginal edge probabilities.

<details>
<summary>Worked solution</summary>

The shared model should show joint probability near 0.37. Independent draws should produce about 0.25.

</details>

## 7. Problem set

1. Why not draw a new component for every edge?
2. What is the single-component limit?
3. Simulate shared and independent component draws with the same marginal edge probabilities.

[Open the problem set](../notebooks/19_gran.ipynb) · [GraphRNN](../notes/18_graphrnn.md) · [DiGress · Discrete Graph Diffusion](../notes/23_digress.md)

Further reading · [GRAN](https://arxiv.org/abs/1910.00760)

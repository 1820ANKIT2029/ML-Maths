# 11.4d · Hidden Markov Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/26_hmm.md) · [Lecture](../lectures/26_hmm.md) · [Notebook](../notebooks/26_hmm.ipynb)

**Syllabus coverage.** HMMs

## 1. How can a sequence of visible clues reveal a hidden process?

A hidden Markov model (HMM) describes a discrete state that changes over time and emits observations. An umbrella is evidence about the weather. Several sightings can change the inferred state of an earlier day through smoothing.

![Hidden Markov Models · The latent state at each time generates one observation. Later evidence can revise an earlier smoothed probability without changing what was known then.](../diagrams/26_hmm.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $z_t,x_t$ | hidden state and observed symbol |
| $A_{ij}$ | transition probability from i to j |
| $\pi$ | initial state column |
| $b_t(j)$ | emission probability of observed symbol given state j |
| $\alpha_t,\beta_t$ | forward and backward messages |
| $K$ | number of hidden states |

$$
p(z,x)=\pi_{z_1}b_1(z_1)\prod_{t=2}^T A_{z_{t-1},z_t}b_t(z_t),\qquad \alpha_t=b_t\odot(A^\top\alpha_{t-1})\tag{1}
$$

Set $\alpha_1=\pi\odot b_1$. The forward message sums the joint mass of all prefixes ending in each state. Its sum at T is the evidence. Divide the forward column by the sum of its entries to filter. With scaling, add log normalizers to recover the sequence log probability.

$$
\beta_T=\mathbf1,\quad \beta_t=A(b_{t+1}\odot\beta_{t+1}),\quad \gamma_t=\frac{\alpha_t\odot\beta_t}{\alpha_t^\top\beta_t}\tag{2}
$$

The backward message is the likelihood of future observations conditional on the current state. Multiplying both directions gives smoothed probabilities $\gamma_t$. For categorical emissions, Baum–Welch training computes expected transition and emission counts with these messages and normalizes each row. Viterbi uses maxima for a joint best path.

## 3. A worked example

Multiply **Transition transpose** by **Current belief**. Predict the shape of **Predicted belief** and compute its top-left entry.

![Transition transpose times Current belief gives Predicted belief](../diagrams/matrix/26_hmm.svg)

$$
\begin{bmatrix}4/5&3/10\\1/5&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5\\2/5\end{bmatrix}=\begin{bmatrix}3/5\\2/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(3/5) + (3/10)(2/5)=3/5$. The prediction is (0.6,0.4). With observation likelihoods (0.2,0.9), the unnormalized weights become (0.12,0.36). Normalizing yields (0.25,0.75).

### How is an expected transition count computed?

Keep both adjacent states fixed while summing out earlier and later states. Multiply the forward mass, transition, next emission and future likelihood.

$$
\xi_t(i,j)\propto\alpha_t(i)A_{ij}b_{t+1}(j)\beta_{t+1}(j),\qquad A_{ij}^{\rm new}=\frac{\sum_{t<T}\xi_t(i,j)}{\sum_{t<T}\gamma_t(i)}\tag{4}
$$

Normalize each pair table over i and j before accumulation. Each row then divides expected departures to j by all expected departures from i. Handle an unvisited state with smoothing or a prior.

## 4. Which states can be used for a real-time decision?

Filtering uses only observations through the decision date. Smoothing is appropriate for retrospective inference.

### Why does the last smoothed belief equal the filtered one?

The final backward vector is all ones. There is no later observation to revise the final filter.

### Recover the likelihood under scaling

Let $u_{t-1}$ be the normalized previous filter. Form $v_t=b_t\odot(A^\top u_{t-1})$, $c_t=\mathbf1^\top v_t$ and $u_t=v_t/c_t$, using $v_1=\pi\odot b_1$. By induction the unscaled forward vector equals $u_t\prod_{s\le t}c_s$. Summing its entries proves the log-likelihood formula for positive $c_s$. A zero normalizer means the observed prefix has zero likelihood.

For $C_{ij}=\sum_{t<T}\xi_t(i,j)$ and $C_i=\sum_j C_{ij}>0$, the row objective $\sum_j C_{ij}\log A_{ij}$ equals a constant minus $C_i\,\mathrm{KL}(C_{i:}/C_i\|A_{i:})$. This proves the row update including zeros.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Hidden state count | latent regimes | distinct patterns merged | redundant unstable states |

**Strength.** Exact sequential inference avoids enumerating exponentially many paths.

**Assumptions and limitations.** Given the current state, emissions are conditionally independent of earlier states and observations. Standard state durations are geometric.

**Time and space.** For T observations filtering costs $O(TK^2)$ time and $O(K)$ working memory beyond parameters. Smoothing typically stores $O(TK)$ messages.

## 6. Experiment

Implement forward and backward messages and compare the smoothed beliefs with explicit enumeration of every short state path.

<details>
<summary>Worked solution</summary>

The enumerated marginals must agree with smoothing. Check that the last smoothed and filtered rows are identical.

</details>

## 7. Problem set

1. Which states can be used for a real-time decision?
2. Why does the last smoothed belief equal the filtered one?
3. Implement forward and backward messages and compare the smoothed beliefs with explicit enumeration of every short state path.

[Open the problem set](../notebooks/26_hmm.ipynb) · [Conditional Random Fields](../notes/25_crf.md) · [Dynamic Bayesian Networks](../notes/27_dynamic_bayesian_networks.md) · [Factor Graphs and Belief Propagation](../notes/28_belief_propagation.md)

Further reading · [HMM](https://www.cs.ubc.ca/~murphyk/Software/HMM/hmm.html) · [BP](https://people.csail.mit.edu/jrennie/papers/other/kschischang-sumproduct-01.pdf)

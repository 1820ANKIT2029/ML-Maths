# 11.4g · Variational Expectation Maximization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/29_variational_em.md) · [Lecture](../lectures/29_variational_em.md) · [Notebook](../notebooks/29_variational_em.ipynb)

### 1. The Big Picture (What & Why)

**How can we estimate model parameters when the latent posterior is difficult to compute?**

Imagine clustering observations while each point's group is unknown. Variational EM alternates between estimating a tractable distribution over hidden assignments and updating the model using those soft assignments. Both steps work on the same lower bound.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose initial parameters and a family of latent distributions
      |
      v
Improve q with parameters fixed in the E-step
      |
      v
Improve model parameters with q fixed in the M-step
~~~

### 3. Visual / Diagram

![Variational Expectation Maximization · The gap at any iteration is a KL divergence. Exact coordinate ascent raises the bound. The evidence can behave differently when the gap changes.](../diagrams/29_variational_em.svg)

The gap at any iteration is a KL divergence. Exact coordinate ascent raises the bound. The evidence can behave differently when the gap changes.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d observation matrix |
| $Z$ | latent assignments |
| $\theta$ | model parameters |
| $q$ | approximate posterior |
| $R$ | n by K responsibility matrix |
| $N_k$ | effective membership of cluster k |
| $M$ | K by d component means |

$$
\mathcal F(q,\theta)=E_q[\log p_\theta(X,Z)]+H(q),\qquad \log p_\theta(X)=\mathcal F(q,\theta)+\mathrm{KL}(q\|p_\theta(Z\mid X))\tag{1}
$$

Entropy $H(q)=-E_q\log q$ rewards uncertainty when evidence is weak. In the E-step maximize the bound over q. The exact posterior closes the gap if allowed. The M-step maximizes the expected complete log likelihood with q fixed. For a Gaussian mixture of fixed unit covariance, the mean-dependent cost is $\tfrac12\sum_{ik}R_{ik}\|x_i-\mu_k\|^2$.

$$
N=R^\top\mathbf1,\qquad M=\operatorname{diag}(N)^{-1}R^\top X,\qquad \pi_k=N_k/n\tag{2}
$$

Set the mean gradient $\sum_iR_{ik}(\mu_k-x_i)$ to zero. Mixture weights $\pi_k$ follow from normalization. Use a prior or reinitialize empty components. An ordinary mixture with independent categorical responsibilities permits exact EM. A restricted family can leave a nonzero gap even after optimization.

#### Worked example

Multiply **Responsibilities transpose** by **Data rows**. Predict the shape of **Weighted sums** and compute its top-left entry.

![Responsibilities transpose times Data rows gives Weighted sums](../diagrams/matrix/29_variational_em.svg)

$$
\begin{bmatrix}1&1/2&0\\0&1/2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&2\\2&4\\4&2\end{bmatrix}=\begin{bmatrix}1&4\\5&4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (1/2)(2) + (0)(4)=1$. Both components have effective count 1.5. The sums (1,4) and (5,4) give means (2/3,8/3) and (10/3,8/3). The middle point contributes half to each.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Variational family size | dependencies or assignments represented | large approximation gap | expensive E-step |

**Strength.** Replaces missing assignments with weighted sufficient statistics.

**Assumptions and limitations.** Exact coordinate updates can reach a local optimum. Stochastic or incomplete updates need separate convergence checks.

**Time and space.** For K spherical components and n observations of width d, one full iteration costs $O(nKd)$ time and $O(nK+Kd)$ working storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare soft EM with a restricted one-hot E-step on a tiny fixed-variance mixture. Track the bound and actual log evidence separately.

**Sanity check.** The bound must never exceed log evidence. Soft EM equality holds just after its exact E-step.

[Open the problem set](../notebooks/29_variational_em.ipynb)

### 7. Interview / Exam One-Liners & Connections

**How is variational EM different from fully Bayesian inference?**

<details>
<summary>Worked solution</summary>

The M-step here estimates a point value of the model parameters. A fully Bayesian treatment assigns the parameters their own posterior distribution.

</details>

**Related topics.** [Variational Inference · ELBO, Mean Field and Structure](../notes/03_variational_inference.md) · [Hidden Markov Models](../notes/26_hmm.md) · [Factor Graphs and Belief Propagation](../notes/28_belief_propagation.md)

Further reading · [EM](https://cs229.stanford.edu/notes2020spring/cs229-notes8.pdf) · [VI](https://arxiv.org/abs/1601.00670)

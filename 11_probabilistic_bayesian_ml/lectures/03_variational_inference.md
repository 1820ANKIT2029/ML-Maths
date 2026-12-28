# 11.1c · Variational Inference · ELBO, Mean Field and Structure

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_variational_inference.md) · [Lecture](../lectures/03_variational_inference.md) · [Notebook](../notebooks/03_variational_inference.ipynb)

**Syllabus coverage.** Variational Inference (ELBO, mean-field, structured)

## 1. What do we lose by fitting a simpler distribution to a complicated posterior?

Variational inference turns integration into optimization over a family of approximations. A mean-field family treats latent variables as independent. Structured families keep chosen dependencies, for example the connection between successive hidden states.

![Variational Inference · ELBO, Mean Field and Structure · For a unit-variance Gaussian pair with correlation 0.8, the optimal independent Gaussian has marginal standard deviation 0.6. It misses uncertainty along the tilted ridge.](../diagrams/03_variational_inference.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x,z$ | observations and latent variables |
| $q_\phi$ | trial density with parameters phi |
| $\mathcal L$ | evidence lower bound or ELBO |
| $q_{-j}$ | all factors except j |
| $\Lambda$ | posterior precision matrix |
| $m,S$ | trial Gaussian mean and covariance |

$$
\log p(x)=\underbrace{E_q[\log p(x,z)-\log q(z)]}_{\mathcal L(q)}+\mathrm{KL}(q(z)\|p(z\mid x))\tag{1}
$$

Insert $p(x,z)=p(z\mid x)p(x)$ and rearrange. Nonnegative divergence gives the bound. Since the evidence is fixed, maximizing the ELBO minimizes the displayed reverse divergence. Under $q=\prod_jq_j$, collect all terms that depend on one factor and normalize their exponentiated expected log joint.

$$
\log q_j^*(z_j)=E_{q_{-j}}\log p(x,z)+c,\qquad S_{\rm MF}=\operatorname{diag}(1/\Lambda_{11},\ldots,1/\Lambda_{dd})\tag{2}
$$

The constant c normalizes the factor. For a d-dimensional Gaussian target the coefficient on $z_j^2$ is $-\Lambda_{jj}/2$, giving that variance. A structured Gaussian can retain covariance blocks. When exact coordinate updates are unavailable, optimize $\phi$ with stochastic gradients of the ELBO.

## 3. A worked example

Multiply **Target covariance** by **Target precision**. Predict the shape of **Identity** and compute its top-left entry.

![Target covariance times Target precision gives Identity](../diagrams/matrix/03_variational_inference.svg)

$$
\begin{bmatrix}1&4/5\\4/5&1\end{bmatrix}\quad\times\quad\begin{bmatrix}25/9&-20/9\\-20/9&25/9\end{bmatrix}=\begin{bmatrix}1&0\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(25/9) + (4/5)(-20/9)=1$. The product verifies the inverse. Marginal variance is one but reciprocal diagonal precision is 9/25. The independent approximation therefore reports variance 0.36 for both coordinates.

### What is the best possible mean-field gap for this Gaussian?

For a centered Gaussian target with covariance $\Sigma$ and a centered Gaussian trial with covariance $S$, take expectations of the two log densities. The quadratic forms give $E_q[z^\top S^{-1}z]=d$ and $E_q[z^\top\Lambda z]=\operatorname{tr}(\Lambda S)$. At the diagonal optimum the trace is $d$.

$$
\mathrm{KL}=\tfrac12[\operatorname{tr}(\Lambda S)-d+\log(\det\Sigma/\det S)]=-\tfrac12\log(1-\rho^2)\tag{4}
$$

The last equality uses unit marginals and correlation $\rho$. At 0.8 the gap is about 0.511 nats. Allowing the full covariance closes this gap.

## 4. Is every increase in the ELBO an increase in the data likelihood?

With model parameters fixed the evidence is constant. An ELBO gain then decreases approximation error.

### When is mean field exact for a Gaussian?

If the precision is diagonal in the chosen coordinates, the target factorizes. A rotation can change how restrictive the family is.

### Why exponentiating is optimal

Assume positive finite evidence, $q$ supported where the posterior is positive and finite expectations. Holding the other factors fixed, set $g(t)=E_{q_{-j}}\log p(x,t,z_{-j})$ and suppose $0<Z=\int e^{g(t)}dt<\infty$. The changing part of the ELBO is

$$
\int q_j(g-\log q_j)=\log Z-\mathrm{KL}(q_j\|e^g/Z).
$$

Its maximum occurs at $q_j=e^g/Z$. For a Gaussian with target mean $u$, a trial mean $m$ adds $(m-u)^\top\Lambda(m-u)/2$ to the KL. Hence the optimum matches the mean. For two coordinates of unit variance and $|\rho|<1$, $\det\Sigma=1-\rho^2$ and each optimal diagonal variance equals $1-\rho^2$. Their product supplies the denominator in the log ratio.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Block size | dependencies retained | uncertainty distorted | expensive dense solves |

**Strength.** Optimization can amortize inference over many examples.

**Assumptions and limitations.** An improving ELBO need not imply good tail coverage. Compare with exact or sampled moments on small problems.

**Time and space.** A diagonal Gaussian uses $O(d)$ storage. A dense covariance uses $O(d^2)$ storage and general factorization costs $O(d^3)$.

## 6. Experiment

Vary Gaussian correlation and calculate the optimal diagonal variance. Compare the analytic KL with the matrix formula.

<details>
<summary>Worked solution</summary>

The gap is zero at independence and positive for both signs of correlation.

</details>

## 7. Problem set

1. Is every increase in the ELBO an increase in the data likelihood?
2. When is mean field exact for a Gaussian?
3. Vary Gaussian correlation and calculate the optimal diagonal variance. Compare the analytic KL with the matrix formula.

[Open the problem set](../notebooks/03_variational_inference.ipynb) · [Markov Chain Monte Carlo · MH, Gibbs, HMC and NUTS](../notes/02_mcmc.md) · [Expectation Propagation](../notes/04_expectation_propagation.md) · [Variational Expectation Maximization](../notes/29_variational_em.md)

Further reading · [VI](https://arxiv.org/abs/1601.00670)

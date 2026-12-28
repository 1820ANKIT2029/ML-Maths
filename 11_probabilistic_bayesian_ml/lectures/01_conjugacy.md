# 11.1a · Exact Inference and Conjugate Priors

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_conjugacy.md) · [Lecture](../lectures/01_conjugacy.md) · [Notebook](../notebooks/01_conjugacy.ipynb)

**Syllabus coverage.** Exact Inference (conjugate priors)

## 1. How much should ten new observations change a prior belief?

Bayes' rule reweights possible parameters by how well they explain the observations. A conjugate prior keeps the posterior in the same distribution family. That gives a calculation we can repeat as new batches arrive and a benchmark for approximate inference.

![Exact Inference and Conjugate Priors · A single success multiplies the prior density by the success probability. After normalization, more mass lies on the right.](../diagrams/01_conjugacy.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $\theta$ | unknown probability of success |
| $a,b$ | positive Beta shape parameters |
| $s,n$ | success count and total trials |
| $X,y$ | n by d design and response column in a second Gaussian example |
| $m_0,S_0$ | prior coefficient mean and covariance |
| $\sigma^2$ | known observation variance |

$$
p(\theta\mid y)\propto\theta^{a-1}(1-\theta)^{b-1}\theta^s(1-\theta)^{n-s},\qquad \theta\mid y\sim\operatorname{Beta}(a+s,b+n-s)\tag{1}
$$

For conditionally independent Bernoulli trials the exponents add. The chance of another success is the posterior mean $(a+s)/(a+b+n)$. With a Beta(2,2) prior and eight successes in ten trials it is $10/14$. In Gaussian regression let $w\sim\mathcal N(m_0,S_0)$ and $y\mid w\sim\mathcal N(Xw,\sigma^2I)$. Collect terms quadratic and linear in w.

$$
S_n^{-1}=S_0^{-1}+X^\top X/\sigma^2,\qquad m_n=S_n(S_0^{-1}m_0+X^\top y/\sigma^2)\tag{2}
$$

Completing the square gives posterior mean $m_n$ and covariance $S_n$. A new covariate column x has predictive mean $x^\top m_n$ and variance $\sigma^2+x^\top S_nx$. Use a positive definite prior covariance and solve the precision system numerically. There is no iterative optimizer here.

## 3. A worked example

Multiply **Posterior covariance** by **Information vector**. Predict the shape of **Posterior mean** and compute its top-left entry.

![Posterior covariance times Information vector gives Posterior mean](../diagrams/matrix/01_conjugacy.svg)

$$
\begin{bmatrix}1/2&0\\0&1/3\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\6\end{bmatrix}=\begin{bmatrix}2\\2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(4) + (0)(6)=2$. The two coefficients both have posterior mean two. The second has smaller variance because its posterior precision is three rather than two.

### Why is the predictive mean a weighted average?

Write the sample proportion as $\bar y=s/n$ for positive n and the prior mean as $\mu_0=a/(a+b)$. Separate the numerator of the posterior mean.

$$
E[\theta\mid y]=\frac{a+b}{a+b+n}\mu_0+\frac{n}{a+b+n}\bar y\tag{4}
$$

The weights sum to one. Four prior units and ten trials give the observed proportion weight $10/14$. Different parameterizations of a prior can imply different effective weights.

## 4. What is the difference between the posterior mode and the next success probability?

For Beta(10,4) the mode is $9/12$. The predictive success probability averages over all possible parameters and equals $10/14$.

### Does processing two batches separately change the posterior?

No. If the same parameter governs both batches, success and failure counts add associatively. Count the prior only once.

### Fill in both normalizations

For positive updated shapes $A=a+s,B=b+n-s$, multiplying the posterior density by $\theta$ raises its first exponent by one. Write $\mathrm{B}$ for the beta function. Integrating gives $\mathrm{B}(A+1,B)/\mathrm{B}(A,B)=A/(A+B)$ by the [beta-function recurrence](../../02_core_math_prerequisites/notes/07_statistical_inference.md#3-prior-information-map-and-prediction). This is the probability of success on a conditionally independent next trial with the same parameter.

For Gaussian regression, expand twice the negative log posterior, dropping terms independent of $w$. Put $P=S_0^{-1}+X^\top X/\sigma^2$ and $h=S_0^{-1}m_0+X^\top y/\sigma^2$, with $\sigma^2>0$. Then

$$
w^\top Pw-2h^\top w
=(w-P^{-1}h)^\top P(w-P^{-1}h)-h^\top P^{-1}h.
$$

Positive definiteness of $P$ makes this integrable. The future response $x^\top w+\varepsilon_*$ has variance $x^\top P^{-1}x+\sigma^2$ because the new noise is independent of $w$ and the observations.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Prior concentration | strength at fixed prior mean | small samples dominate | slow adaptation |

**Strength.** Exact updates give a reference for approximate algorithms.

**Assumptions and limitations.** A conjugate calculation can be exact under an unsuitable likelihood. Check whether trials share a stable success probability.

**Time and space.** Beta updates take constant space and work per trial. Dense Gaussian regression costs $O(nd^2+d^3)$ time and $O(d^2)$ sufficient-statistic storage.

## 6. Experiment

Update a Beta prior sequentially, compare with the batch posterior and integrate the posterior predictive probability on a grid.

<details>
<summary>Worked solution</summary>

The numerical integral should agree with the analytic posterior mean and the two batch orders should agree.

</details>

## 7. Problem set

1. What is the difference between the posterior mode and the next success probability?
2. Does processing two batches separately change the posterior?
3. Update a Beta prior sequentially, compare with the batch posterior and integrate the posterior predictive probability on a grid.

[Open the problem set](../notebooks/01_conjugacy.ipynb) · [Markov Chain Monte Carlo · MH, Gibbs, HMC and NUTS](../notes/02_mcmc.md) · [Variational Inference · ELBO, Mean Field and Structure](../notes/03_variational_inference.md) · [Last-Layer Laplace](../notes/12_last_layer_laplace.md)

Further reading · [Conjugacy](https://www.statlect.com/fundamentals-of-statistics/conjugate-prior) · [GPML](https://gaussianprocess.org/gpml/chapters/)

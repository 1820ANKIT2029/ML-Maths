# Bayesian inference revision guide

[Module 11](README.md) · [Worked example](#one-sensor-three-questions) · [Method selection](#choosing-an-inference-method) · [Practice](#practice)

## Notation

A probability model specifies which quantities are treated as random, what has been observed and which dependencies are assumed. Read the symbols in each lesson locally. For instance, K can mean a covariance matrix or a count of discrete states.

| Symbol | Meaning |
|---|---|
| $D=(X,y)$ | Observed inputs and targets. X typically has n rows and d columns. |
| $\theta,z$ | Model parameters and unobserved variables, respectively |
| $p(\theta)$ | Prior belief about parameters before the current observations |
| $p(D\mid\theta)$ | Likelihood, the data probability or density evaluated as a function of the parameters |
| $p(D)$ | Evidence, also called the marginal likelihood |
| $p(\theta\mid D)$ | Posterior belief after conditioning on D |
| $q_\phi$ | Approximate distribution with tunable parameters $\phi$ |
| $x_*,f_*,y_*$ | A query input, its latent function value and its future noisy observation |
| $E_q[g]$ | Average of a function g under distribution q |
| $\mathcal N(m,S)$ | Gaussian with mean column m and covariance matrix S |
| $\Lambda=S^{-1}$ | Precision matrix for a nonsingular covariance |
| $I,\mathbf1,\operatorname{diag}(v)$ | Identity, column of ones and diagonal matrix formed from v |
| $A^\top,A^{-1},\det A$ | Transpose, inverse when it exists and determinant of a square matrix |
| $\operatorname{tr}(A),\odot$ | Sum of diagonal entries and elementwise multiplication |
| $\nabla F,\nabla^2 F$ | Column of first derivatives and matrix of second derivatives |
| $\sigma(a)$ | Logistic sigmoid $1/(1+\exp(-a))$. A standalone $\sigma$ may instead represent a standard deviation. |
| $\mathrm{KL}(q\Vert p)$ | Expected log density ratio $E_q[\log q-\log p]$. Direction matters. |

A hat marks an estimate. A star marks a query or an optimum depending on context. A proportionality sign $\propto$ hides only factors constant in the variable of interest. All logarithms are natural unless stated otherwise.

### Bayes' rule and prediction

$$
p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{\int p(D\mid u)p(u)\,du},
\qquad
p(y_*\mid x_*,D)=\int p(y_*\mid x_*,\theta)p(\theta\mid D)\,d\theta.
$$

The first integral uses a dummy parameter u to compute the evidence. The second averages conditional predictions. It assumes that the query outcome is conditionally independent of the observed data given its input and parameters. For discrete unknowns replace integrals by sums. A continuous density may exceed one, but the probability of an interval is its integrated density.

~~~text
                 prior p(theta)
                       |
observed data --> likelihood
                       |
                normalize product
                       v
                 posterior over theta
                       |
new input ------> average conditional predictions
                       v
                 distribution of a new outcome
~~~

## One sensor, three questions

Suppose the unknown signal $\theta$ has prior $\mathcal N(0,4)$. A sensor reports three readings $y=(1,2,3)^\top$. Each reading equals the signal plus independent Gaussian noise with variance one. Treat the noise level as known.

### 1. What does the likelihood alone say?

Ignoring additive constants, the negative log likelihood is $\tfrac12\sum_i(y_i-\theta)^2$. Its derivative is $3\theta-6$, so the maximum likelihood estimate is two. This calculation does not yet use the prior.

### 2. What is the posterior?

The prior contributes $\theta^2/8$ to the negative log joint. Collect terms and complete the square.

$$
-\log p(\theta\mid y)
=\tfrac12\left[\left(3+\tfrac14\right)\theta^2-12\theta\right]+c
=\tfrac12\frac{13}{4}\left(\theta-\frac{24}{13}\right)^2+c'.
$$

The constants c and $c'$ absorb terms independent of the parameter. The posterior is

$$
\theta\mid y\sim\mathcal N\left(\frac{24}{13},\frac4{13}\right).
$$

The mean is about 1.846. The prior pulls it toward zero. Its standard deviation is $\sqrt{4/13}\approx0.555$. Gaussian symmetry makes the mean and mode coincide. For a skewed posterior these can be different.

### 3. How uncertain is a fresh reading?

A new reading adds an independent noise term. The posterior predictive mean is unchanged and the variances add.

$$
y_*\mid y\sim\mathcal N\left(\frac{24}{13},\frac{17}{13}\right),\qquad
\frac{17}{13}=\underbrace{\frac4{13}}_{\text{signal uncertainty}}+\underbrace{1}_{\text{measurement noise}}.
$$

A central 95 percent posterior interval for the signal is approximately $[0.76,2.93]$. A central 95 percent predictive interval for the next reading is approximately $[-0.40,4.09]$. The second interval answers a different question. See [uncertainty decomposition](notes/14_uncertainty.md).

## The same calculation in matrix form

For a general linear model let $w\in\mathbb R^d$, $X\in\mathbb R^{n\times d}$, $w\sim\mathcal N(m_0,S_0)$ and $y\mid w\sim\mathcal N(Xw,R)$. The matrices $S_0$ and R are positive definite prior and noise covariances. Expand the two quadratic penalties.

$$
F(w)=\tfrac12(w-m_0)^\top S_0^{-1}(w-m_0)+\tfrac12(y-Xw)^\top R^{-1}(y-Xw).
$$

The coefficient of the quadratic term is the posterior precision. The remaining linear terms form the information vector h.

$$
\nabla F(w)=\underbrace{(S_0^{-1}+X^\top R^{-1}X)}_{\Lambda_n}w-
\underbrace{(S_0^{-1}m_0+X^\top R^{-1}y)}_{h_n},\qquad
\Lambda_n m_n=h_n,\quad S_n=\Lambda_n^{-1}.
$$

The sensor example has a single column of ones, $R=I_3$, $S_0=[4]$ and $m_0=0$.

$$
X^\top X=\begin{bmatrix}1&1&1\end{bmatrix}
\begin{bmatrix}1\\1\\1\end{bmatrix}=3,\quad
X^\top y=\begin{bmatrix}1&1&1\end{bmatrix}
\begin{bmatrix}1\\2\\3\end{bmatrix}=6.
$$

So $\Lambda_n=1/4+3=13/4$ and $m_n=6/(13/4)=24/13$. This is the scalar calculation again. For many features, solve the system using a factorization. The inverse notation describes the mathematical result.

**How to read the matrix figures.** Multiply the teal row by the amber column and add the products to recover the navy entry. If the factors are m by d and d by k, the output is m by k. For Gaussian propagation, a common expression is $ASA^\top$. It is the covariance of $Aw+b$ when w has covariance S and b is fixed.

### One bridge between Bayesian regression and Gaussian processes

A Gaussian prior on linear weights induces a Gaussian distribution over function values. If $f=Xw$ then

$$
E[f]=Xm_0,\qquad \operatorname{Cov}(f)=XS_0X^\top,\qquad k(x,x')=x^\top S_0x'.
$$

This is a linear kernel. [GP regression](notes/15_gp_regression.md) starts directly from a kernel, allowing nonlinear functions without constructing all features explicitly. [Last-layer Laplace](notes/12_last_layer_laplace.md) uses learned features and a local Gaussian approximation for the output weights.

## Choosing an inference method

| Situation | Start with | What to check |
|---|---|---|
| Prior and likelihood yield a tractable family | [Conjugacy](notes/01_conjugacy.md) | Update the same data in two batches and compare. |
| The unnormalized posterior can be evaluated | [MCMC](notes/02_mcmc.md) | Multiple chains, effective sample sizes, convergence and divergences |
| A scalable fitted approximation is needed | [Variational inference](notes/03_variational_inference.md) | Compare moments and dependencies against a small exact problem. |
| One dominant interior mode has reliable curvature | [Laplace](notes/07_laplace.md) | Hessian eigenvalues, parameter support and missed modes |
| Local factors have tractable tilted moments | [EP](notes/04_expectation_propagation.md) | Cavity validity, convergence and moment error |
| Simulation is easy but likelihood evaluation is difficult | [ABC](notes/05_abc.md) | Summary choice and tolerance sensitivity |
| Observations arrive over time | [Particle filtering](notes/06_particle_filters.md) | Effective particle count and ancestor diversity |
| Discrete factors form a tree | [Belief propagation](notes/28_belief_propagation.md) | Verify with enumeration on a tiny graph. |
| Messages travel around cycles | [Loopy BP](notes/30_loopy_bp.md) | Inspect both fixed-point residual and marginal error. |

### Four checks before trusting a result

1. **Support.** A probability is between zero and one. A variance is nonnegative. A Gaussian approximation on the real line can put mass outside a constrained parameter's valid domain.
2. **Normalization.** Discrete masses sum to one. For long products, use log probabilities and the stable identity $\log\sum_i e^{a_i}=m+\log\sum_i e^{a_i-m}$ with $m=\max_i a_i$ when m is finite.
3. **Uncertainty.** Simulation error is uncertainty in an estimate obtained with finitely many draws. Predictive uncertainty describes an unknown future outcome. More draws reduce the former even if the latter is unchanged.
4. **Evaluation.** Choose priors and preprocessing without test outcomes. For predictive intervals compare coverage and width by subgroup. For probabilities inspect reliability and held-out log loss. For time series distinguish filtering from retrospective smoothing.

## Practice

1. If the prior variance in the sensor example goes to infinity, what happens to the posterior mean and variance?
2. Why does Laplace recover the exact answer in that example?
3. For two equally weighted predictions with means one and three and variance two each, what is the mixture variance?
4. Can a stable sequence of loopy messages still have the wrong marginals?

<details>
<summary>Worked answers</summary>

1. Prior precision tends to zero, so the mean approaches the sample average two and variance approaches one third.
2. The negative log joint is already quadratic. Its Hessian is the exact posterior precision and the discarded higher-order terms vanish.
3. The within-component variance is two. The component means differ from their average by one in either direction. Adding their variance gives three.
4. Yes. Convergence means the update equations agree locally. A cycle can return correlated evidence to its source. Compare the [loopy BP notebook](notebooks/30_loopy_bp.ipynb) with the [tree calculation](notebooks/28_belief_propagation.ipynb).

</details>

Further reading · [CS229 course archive](https://github.com/maxim5/cs229-2018-autumn) · [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/chapters/) · [Variational inference review](https://arxiv.org/abs/1601.00670) · [Stan MCMC reference](https://mc-stan.org/docs/reference-manual/mcmc.html)

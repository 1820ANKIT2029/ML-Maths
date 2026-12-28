# 11.3b · Gaussian Process Classification

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/16_gp_classification.md) · [Lecture](../lectures/16_gp_classification.md) · [Notebook](../notebooks/16_gp_classification.ipynb)

**Syllabus coverage.** GP Classification

## 1. Why does changing a continuous target into a binary label make GP inference harder?

Use a Gaussian process for a latent score and pass it through a sigmoid to get a probability. Labels now have a Bernoulli likelihood. Multiplying it by the Gaussian prior gives a non-Gaussian posterior. Laplace approximation provides one practical route.

![Gaussian Process Classification · At a zero mean, a symmetric logit distribution gives probability one half. The illustrated broad distribution pulls confident plug-in predictions toward one half.](../diagrams/16_gp_classification.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $f$ | n latent training scores |
| $K$ | positive definite prior covariance |
| $y$ | binary labels |
| $p$ | sigmoid probabilities |
| $W$ | diagonal likelihood curvature |
| $k_*$ | covariances between training and one test point |

$$
F(f)=\tfrac12 f^\top K^{-1}f+\sum_i[\log(1+e^{f_i})-y_if_i],\qquad \nabla F=K^{-1}f+p-y\tag{1}
$$

F is the negative log posterior up to a constant. Set $p_i=\sigma(f_i)$. Differentiating again gives $H=K^{-1}+W$ with $W_{ii}=p_i(1-p_i)$. Solve $H\Delta=-\nabla F$ and update f until convergence. At mode $\hat f$ approximate the posterior by $\mathcal N(\hat f,H^{-1})$.

$$
a=K^{-1}k_*,\quad m_*=a^\top\hat f,\quad v_*=k_{**}-k_*^\top a+a^\top H^{-1}a,\quad P(y_*=1\mid y)\approx E_{z\sim\mathcal N(m_*,v_*)}[\sigma(z)]\tag{2}
$$

The prior test variance is $k_{**}$. Conditional on f, GP regression gives the first two variance terms. Uncertainty about f adds the third. Use quadrature or sampling for the sigmoid expectation. Expectation propagation offers a different Gaussian approximation.

## 3. A worked example

Multiply **Prior precision** by **Latent scores**. Predict the shape of **Prior gradient** and compute its top-left entry.

![Prior precision times Latent scores gives Prior gradient](../diagrams/matrix/16_gp_classification.svg)

$$
\begin{bmatrix}2&-1\\-1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}3\\-3\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (-1)(-1)=3$. The prior gradient is (3,-3). A minimizing step pulls these adjacent scores together. An opposing label pattern must supply enough likelihood evidence to overcome this smoothing.

### How does symmetry fix the probability at the boundary?

If z and its negative have the same distribution, then both sigmoid expectations are equal. Use the complementary probability identity.

$$
E[\sigma(z)]=\tfrac12 E[\sigma(z)+\sigma(-z)]=1/2\tag{4}
$$

This holds at any variance when the logit law is symmetric about zero. The same class probability can reflect very different latent uncertainty.

## 4. Why not regress on zeros and ones with Gaussian noise?

That model can produce predictions outside the probability interval and implies an observation variance unrelated to the Bernoulli mean.

### What happens at a distant test point with zero prior mean?

If its cross-covariance vanishes, the latent posterior returns to the symmetric prior and the predictive probability is one half.

### Marginalize the training logits

Assume $K\succ0$. The Gaussian prior decomposes the query as $f_*=a^\top f+\delta$, where $\delta$ is independent of $f$ and has variance $k_{**}-k_*^\top a$. The observation likelihood depends on $f$ alone, so conditioning on labels leaves this residual independent. Substitute the Gaussian approximation for $f$. The variance of its linear projection is $a^\top H^{-1}a$, which must be added to the residual variance. Both are nonnegative.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Kernel amplitude | prior logit variation | probabilities stay near half | extreme latent scores |

**Strength.** Probabilities account for local score uncertainty.

**Assumptions and limitations.** Laplace misses skewness and the logistic integral needs approximation. Check held-out log loss and reliability.

**Time and space.** For n observations and I dense Newton steps a direct implementation uses $O(In^3)$ time and $O(n^2)$ space.

## 6. Experiment

Find the binary GP mode with Newton steps and integrate the predictive sigmoid with Gauss–Hermite quadrature.

<details>
<summary>Worked solution</summary>

Check the gradient norm at convergence and compare integrated with plug-in probabilities.

</details>

## 7. Problem set

1. Why not regress on zeros and ones with Gaussian noise?
2. What happens at a distant test point with zero prior mean?
3. Find the binary GP mode with Newton steps and integrate the predictive sigmoid with Gauss–Hermite quadrature.

[Open the problem set](../notebooks/16_gp_classification.ipynb) · [Expectation Propagation](../notes/04_expectation_propagation.md) · [Laplace Approximation](../notes/07_laplace.md) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md)

Further reading · [GPML](https://gaussianprocess.org/gpml/chapters/) · [Laplace](https://arxiv.org/abs/2106.14806) · [EP](https://arxiv.org/abs/1301.2294)

# 11.2c · Deep Ensembles

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_deep_ensembles.md) · [Lecture](../lectures/10_deep_ensembles.md) · [Notebook](../notebooks/10_deep_ensembles.ipynb)

**Syllabus coverage.** Deep Ensembles

## 1. How do several independently trained networks express disagreement?

Train several networks on the same task with different initial weights and minibatch orders. Each can predict a mean and noise variance. Their equally weighted mixture captures both noise within a network and differences between networks.

![Deep Ensembles · Members can agree near observed inputs and diverge in sparse regions. Shared errors can also make all members confident in the same wrong answer.](../diagrams/10_deep_ensembles.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $M$ | ensemble size |
| $\mu_m,v_m$ | member mean and positive variance |
| $y$ | regression target |
| $U,V$ | n by M matrices of means and variances |
| $w$ | uniform M-vector of mixture weights |

$$
p(y\mid x)=\frac1M\sum_m\mathcal N(y;\mu_m(x),v_m(x)),\qquad L_m=\frac12\left[\log v_m+\frac{(y-\mu_m)^2}{v_m}\right]\tag{1}
$$

The member loss is Gaussian negative log likelihood up to a constant. The log variance prevents unlimited variance inflation. Output a softplus variance plus a floor. Train each network by gradients of its own loss. For classification average the probability vectors.

$$
\bar\mu=Uw,\quad v=Vw+(U\odot U)w-\bar\mu\odot\bar\mu,\quad w=\mathbf1/M\tag{2}
$$

Compute the second moment of each Gaussian as variance plus squared mean and subtract the squared mixture mean. This is exact for the finite mixture, so use divisor M for between-member variance. For multimodal distributions use mixture quantiles rather than a symmetric Gaussian interval.

## 3. A worked example

Multiply **Member means** by **Weights**. Predict the shape of **Mixture mean** and compute its top-left entry.

![Member means times Weights gives Mixture mean](../diagrams/matrix/10_deep_ensembles.svg)

$$
\begin{bmatrix}1&3\\4&4\\2&6\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}2\\4\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (3)(1/2)=2$. Between-member variances are one, zero and four. With conditional variance 0.25 everywhere, total variances are 1.25, 0.25 and 4.25.

### Why does a shared bias remain?

Let each prediction error equal fixed bias b plus a zero-mean fluctuation with variance v. Suppose different fluctuations have correlation r. Sum the M diagonal and $M(M-1)$ cross terms.

$$
E[\bar e^2]=b^2+v\left(r+\frac{1-r}M\right)\tag{4}
$$

With unit variance, zero bias and correlation 0.5, ten members give error 0.55. Even infinitely many such members leave 0.5 from the common variation.

## 4. What is wrong with averaging standard deviations?

It discards the spread of the component means and generally fails even for components with a common mean but different variances.

### Can a mixture with one member express uncertainty?

Its conditional variance can be positive. Its between-member variance is exactly zero.

### Two checks on averaging

If $s_m=\sqrt{v_m}$ and $\bar s$ is the mean scale, the gap between the mixture variance and $\bar s^2$ equals
$$
\frac1M\sum_m(s_m-\bar s)^2+\frac1M\sum_m(\mu_m-\bar\mu)^2.
$$
Both terms are nonnegative. Equality requires constant means and constant scales. In the separate repeated-training calculation with $v>0$ and $M>1$, the variance of the sum is $Mv[1+(M-1)r]$. This requires $r\ge-1/(M-1)$, so a fixed negative correlation cannot persist as $M$ tends to infinity.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Ensemble size | number of fitted hypotheses | unstable disagreement | high latency |

**Strength.** Parallel independent training is straightforward.

**Assumptions and limitations.** Independent optimization need not sample a Bayesian posterior. Shared data bias can produce confident mistakes.

**Time and space.** M members require M model fits, M forward passes and $O(MP)$ parameter storage for P weights each.

## 6. Experiment

Fit four small regressors with different seeds. Add a known noise variance and compare the exact mixture variance with simulated draws.

<details>
<summary>Worked solution</summary>

The total variance should never fall below the supplied noise floor. Inspect extrapolation separately.

</details>

## 7. Problem set

1. What is wrong with averaging standard deviations?
2. Can a mixture with one member express uncertainty?
3. Fit four small regressors with different seeds. Add a known noise variance and compare the exact mixture variance with simulated draws.

[Open the problem set](../notebooks/10_deep_ensembles.ipynb) · [Monte Carlo Dropout](../notes/09_mc_dropout.md) · [SWAG · Stochastic Weight Averaging Gaussian](../notes/11_swag.md) · [Epistemic and Aleatoric Uncertainty](../notes/14_uncertainty.md)

Further reading · [Ensembles](https://arxiv.org/abs/1612.01474) · [Uncertainty](https://arxiv.org/abs/1703.04977)

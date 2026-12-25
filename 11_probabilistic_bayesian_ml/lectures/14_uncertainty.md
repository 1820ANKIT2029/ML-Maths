# 11.2g · Epistemic and Aleatoric Uncertainty

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/14_uncertainty.md) · [Lecture](../lectures/14_uncertainty.md) · [Notebook](../notebooks/14_uncertainty.ipynb)

**Syllabus coverage.** Epistemic vs Aleatoric Uncertainty

## 1. Which part of a prediction interval could more training data reduce?

A sensor may vary on repeated readings even when the underlying signal is known. This conditional randomness is aleatoric uncertainty. Uncertainty about the learned signal or parameters is epistemic. The split depends on which inputs and model assumptions we condition on.

![Epistemic and Aleatoric Uncertainty · With unit prior and observation variance, n readings shrink the posterior mean uncertainty to 1/(1+n). Fresh measurement noise stays at one.](../diagrams/14_uncertainty.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $Y$ | future response |
| $W$ | uncertain model parameters |
| $D$ | training data |
| $\mu_W,v_W$ | conditional mean and variance at fixed input x |
| $M$ | S by k matrix of sampled mean vectors |
| $R_s$ | conditional covariance for draw s |

$$
\operatorname{Var}(Y\mid x,D)=\underbrace{E_W[v_W]}_{\text{aleatoric}}+\underbrace{\operatorname{Var}_W(\mu_W)}_{\text{epistemic}}\tag{1}
$$

Subtract the predictive mean $\bar\mu$ from Y and write the difference as $(Y-\mu_W)+(\mu_W-\bar\mu)$. The cross term has expectation zero because $E[Y-\mu_W\mid W,x]=0$. Square and average to obtain the law of total variance.

$$
J=I-\mathbf1\mathbf1^\top/S,\qquad \Sigma_{\rm mix}=\frac1S\sum_sR_s+\frac1S M^\top JM\tag{2}
$$

This is the exact covariance of an equally weighted finite mixture. If estimating an underlying posterior covariance from independent draws, use $S-1$ in the sample term for an unbiased estimate. Learn each component from a likelihood that models noise and validate predicted intervals against outcomes.

## 3. A worked example

Multiply **Centering** by **Mean rows**. Predict the shape of **Deviations** and compute its top-left entry.

![Centering times Mean rows gives Deviations](../diagrams/matrix/14_uncertainty.svg)

$$
\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\3&2\end{bmatrix}=\begin{bmatrix}-1&0\\1&0\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (-1/2)(3)=-1$. The mean vectors disagree along the first coordinate only. The mixture of their centered outer products is diagonal with entries one and zero. Adding conditional covariance $0.25I$ gives variances 1.25 and 0.25.

### Why can a classifier be uncertain for two different reasons?

Compare two equally weighted binary classifiers. Pair A predicts 0.5 and 0.5. Pair B predicts zero and one. Both predictive means equal 0.5.

$$
\operatorname{Var}(Y)=E[p(1-p)]+\operatorname{Var}(p)=0.25\tag{4}
$$

For pair A the entire variance is conditional. For pair B it is entirely disagreement. The common marginal prediction hides this distinction.

## 4. Can aleatoric uncertainty ever decrease?

Yes, when changing the information or measurement process. Adding an informative feature may reduce conditional variance even if collecting more rows with unchanged inputs cannot.

### What if every model is confidently wrong?

Disagreement may be tiny. Check calibration and errors across representative deployment groups, particularly under distribution shift.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Posterior sample count | moment precision | unstable decomposition | extra inference time |

**Strength.** Separates possible benefits of data collection from measurement quality.

**Assumptions and limitations.** Different model classes can assign the same total variance to different sources. Missing covariates can look like noise.

**Time and space.** Streaming k marginal variances over S predictions takes $O(Sk)$ work and $O(k)$ memory. Joint covariance costs $O(Sk^2)$.

## 6. Experiment

Use two binary predictors whose probabilities move from agreement to opposite certainty while retaining mean one half.

<details>
<summary>Worked solution</summary>

Both components must be nonnegative and their sum must stay one quarter throughout.

</details>

## 7. Problem set

1. Can aleatoric uncertainty ever decrease?
2. What if every model is confidently wrong?
3. Use two binary predictors whose probabilities move from agreement to opposite certainty while retaining mean one half.

[Open the problem set](../notebooks/14_uncertainty.ipynb) · [Bayesian Neural Networks](../notes/08_bayesian_neural_networks.md) · [Deep Ensembles](../notes/10_deep_ensembles.md) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md)

Further reading · [Uncertainty](https://arxiv.org/abs/1703.04977) · [Ensembles](https://arxiv.org/abs/1612.01474)

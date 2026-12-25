# 11.2g · Epistemic and Aleatoric Uncertainty

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/14_uncertainty.md) · [Lecture](../lectures/14_uncertainty.md) · [Notebook](../notebooks/14_uncertainty.ipynb)

### 1. The Big Picture (What & Why)

**Which part of a prediction interval could more training data reduce?**

A sensor may vary on repeated readings even when the underlying signal is known. This conditional randomness is aleatoric uncertainty. Uncertainty about the learned signal or parameters is epistemic. The split depends on which inputs and model assumptions we condition on.

### 2. How It Works (Intuition & Algorithm)

~~~text
Predict a distribution for each plausible model
      |
      v
Average within-model variance and measure between-model disagreement
      |
      v
Add the components and evaluate on held-out data
~~~

### 3. Visual / Diagram

![Epistemic and Aleatoric Uncertainty · With unit prior and observation variance, n readings shrink the posterior mean uncertainty to 1/(1+n). Fresh measurement noise stays at one.](../diagrams/14_uncertainty.svg)

With unit prior and observation variance, n readings shrink the posterior mean uncertainty to 1/(1+n). Fresh measurement noise stays at one.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Centering** by **Mean rows**. Predict the shape of **Deviations** and compute its top-left entry.

![Centering times Mean rows gives Deviations](../diagrams/matrix/14_uncertainty.svg)

$$
\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\3&2\end{bmatrix}=\begin{bmatrix}-1&0\\1&0\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (-1/2)(3)=-1$. The mean vectors disagree along the first coordinate only. The mixture of their centered outer products is diagonal with entries one and zero. Adding conditional covariance $0.25I$ gives variances 1.25 and 0.25.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Posterior sample count | moment precision | unstable decomposition | extra inference time |

**Strength.** Separates possible benefits of data collection from measurement quality.

**Assumptions and limitations.** Different model classes can assign the same total variance to different sources. Missing covariates can look like noise.

**Time and space.** Streaming k marginal variances over S predictions takes $O(Sk)$ work and $O(k)$ memory. Joint covariance costs $O(Sk^2)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Use two binary predictors whose probabilities move from agreement to opposite certainty while retaining mean one half.

**Sanity check.** Both components must be nonnegative and their sum must stay one quarter throughout.

[Open the problem set](../notebooks/14_uncertainty.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can aleatoric uncertainty ever decrease?**

<details>
<summary>Worked solution</summary>

Yes, when changing the information or measurement process. Adding an informative feature may reduce conditional variance even if collecting more rows with unchanged inputs cannot.

</details>

**Related topics.** [Bayesian Neural Networks](../notes/08_bayesian_neural_networks.md) · [Deep Ensembles](../notes/10_deep_ensembles.md) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md)

Further reading · [Uncertainty](https://arxiv.org/abs/1703.04977) · [Ensembles](https://arxiv.org/abs/1612.01474)

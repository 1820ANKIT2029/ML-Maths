# 09.4e · Gaussian Process Forecasting

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/32_gaussian_process.md) · [Lecture](../lectures/32_gaussian_process.md) · [Notebook](../notebooks/32_gaussian_process.ipynb)

**Syllabus coverage.** GP regression for TS

## 1. How does a model express uncertainty between observations and beyond the last date?

A Gaussian process places a joint probability distribution over values at different times. A kernel encodes how strongly nearby dates or matching seasonal phases should inform one another.

![Gaussian Process Forecasting · Mean plus SD and Mean minus SD](../diagrams/32_gaussian_process.svg)

As correlation with observed dates declines, a stationary model can return toward its prior uncertainty.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $K$ | n by n training kernel |
| $C$ | training covariance including noise |
| $K_*$ | n by H train-to-future covariance |
| $K_{**}$ | future prior covariance |
| $y$ | centered observations |
| $\sigma^2$ | independent noise variance |

$$
C=K+\sigma^2 I,\qquad \begin{bmatrix}y\\f_*\end{bmatrix}\sim\mathcal N\left(0,\begin{bmatrix}C&K_*\\K_*^\top&K_{**}\end{bmatrix}\right)\tag{1}
$$

Subtract $K_*^\top C^{-1}y$ from the latent future vector $f_*$. The residual cross-covariance with y is $K_*^\top-K_*^\top C^{-1}C=0$. Joint normality makes the residual independent of y. For positive definite $C$, set $D=K_*^\top C^{-1}$. The residual covariance is $K_{**}-DK_*-K_*^\top D^\top+DCD^\top$. Since $DC=K_*^\top$, the last two terms cancel. Independence makes this the conditional covariance of $f_*$.

$$
\mu_*=K_*^\top C^{-1}y,\quad \Sigma_*=K_{**}-K_*^\top C^{-1}K_*\tag{2}
$$

Add observation variance to the diagonal when predicting future measurements. Use Cholesky solves, with kernel parameters fitted by training marginal likelihood. A periodic kernel lets distant cycles share information.

## 3. A worked example

Multiply **Future covariance rows** by **Solved coefficients**. Predict the dimensions of **Posterior mean** and compute its top-left entry.

![Future covariance rows times Solved coefficients gives Posterior mean](../diagrams/matrix/32_gaussian_process.svg)

$$
\begin{bmatrix}4/5&2/5\\2/5&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}6/5\\3/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(2) + (2/5)(-1)=6/5$. The coefficient column represents $C^{-1}y$. Predictions 1.2 and 0.6 shrink as correlations decline. The first matrix contains cross-covariances, not row-normalized weights.

### How much can a single noisy observation teach us?

Suppose the latent value has prior variance one and the observation adds independent noise of variance three. Condition on one observed value of eight at the same input.

$$
\mu_*=\frac{1}{1+3}8=2,\quad V_*=1-\frac{1^2}{1+3}=0.75\tag{4}
$$

The uncertainty of the latent quantity falls to 0.75. A future noisy reading has variance 3.75 after adding fresh noise. Always state which quantity an interval describes.

## 4. Why add observation noise to the forecast variance?

An unseen independent measurement error has zero covariance with the latent forecast. Their variances add, even if the latent path is precisely known.

### How informative is one noisy observation?

With prior variance one, noise variance one and observed value four, the latent posterior mean is two and posterior variance is one half. A second noisy reading at that same point has predictive variance 1.5.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Length scale | correlation range | spiky fit | over-smoothing |

**Strength.** A kernel specifies a full joint predictive covariance.

**Assumptions and limitations.** Stationary kernels alone may revert toward an implausible long-run mean. Avoid explicit inverses.

**Time and space.** Exact fitting costs $O(n^3)$ time and $O(n^2)$ memory. One predictive variance costs $O(n^2)$ after factorization.

## 6. Experiment

Fit a fixed radial-kernel process on a short prefix and examine posterior uncertainty over later times.

<details>
<summary>Worked solution</summary>

Far from the data the latent variance approaches its prior. The mean returns toward zero in this centered example.

</details>

## 7. Problem set

1. Why add observation noise to the forecast variance?
2. How informative is one noisy observation?
3. Fit a fixed radial-kernel process on a short prefix and examine posterior uncertainty over later times.

[Open the problem set](../notebooks/32_gaussian_process.ipynb) · [Quantile Regression](../notes/28_quantile_regression.md) · [Conformal Prediction Intervals](../notes/34_conformal.md)

Further reading · [Gaussian processes](https://scikit-learn.org/stable/modules/gaussian_process.html)

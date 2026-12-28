# 09.4f · Monte Carlo Dropout Forecasting

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/33_mc_dropout.md) · [Lecture](../lectures/33_mc_dropout.md) · [Notebook](../notebooks/33_mc_dropout.ipynb)

**Syllabus coverage.** MC Dropout forecasting

## 1. What can repeated stochastic forward passes tell us about forecast uncertainty?

Monte Carlo dropout keeps selected dropout layers active at prediction time. Different sampled subnetworks produce different conditional means. This spread approximates model uncertainty under a particular training and sampling setup.

![Monte Carlo Dropout Forecasting · Mask A and Mask B](../diagrams/33_mc_dropout.svg)

Both paths condition on the same observed history. Spread between them excludes observation noise unless modeled separately.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $Y$ | M sampled forecast rows by H horizons |
| $\bar y$ | H mean forecasts |
| $J$ | M by M centering matrix |
| $S$ | sample covariance |
| $R_m$ | conditional noise covariance |

$$
\bar y=Y^\top\mathbf1/M,\quad J=I-\mathbf1\mathbf1^\top/M,\qquad S=Y^\top JY/(M-1)\tag{1}
$$

Multiplying by J subtracts the sample mean from each forecast row. Since J is symmetric and idempotent, the centered cross-product reduces to $Y^\top JY$. Use at least two samples. The law of total covariance gives the estimate

$$
\widehat{\operatorname{Cov}}(y\mid x)=S+\frac1M\sum_{m=1}^M R_m\tag{2}
$$

Let a mask $D$ give conditional mean $\mu_D$ and noise $\epsilon_D$ with $E[\epsilon_D\mid D,x]=0$. Subtracting the overall mean gives $(\mu_D-E[\mu_D\mid x])+\epsilon_D$. The cross terms vanish by conditioning on $D,x$. The first term in the estimator is the sample covariance of independently drawn conditional means. The second averages noise conditional on a sampled model. For coherent recurrent paths consider retaining a mask throughout a path. Validate coverage empirically on later origins.

## 3. A worked example

Multiply **Averaging row** by **Forecast draws**. Predict the dimensions of **Predictive mean** and compute its top-left entry.

![Averaging row times Forecast draws gives Predictive mean](../diagrams/matrix/33_mc_dropout.svg)

$$
\begin{bmatrix}1/3&1/3&1/3\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\2&4\\3&6\end{bmatrix}=\begin{bmatrix}2&4\end{bmatrix}\tag{3}
$$

The first entry is $(1/3)(1) + (1/3)(2) + (1/3)(3)=2$. The mean is $(2,4)$ and sample variances are one and four. Positive covariance means these horizons move together across masks.

### Why divide surviving activations by keep probability?

Let m be a Bernoulli mask with keep probability q and v a fixed scalar contribution. Compute the first two moments using $m^2=m$.

$$
E[mv/q]=v,\quad E[(mv/q)^2]=v^2/q,\qquad \operatorname{Var}(mv/q)=v^2(1-q)/q\tag{4}
$$

At q equal to 0.8 and contribution two, the mean stays two and the variance is one. Independent masks let a linear head sum the component variances.

## 4. Does more sampling remove model uncertainty?

The estimated mean stabilizes. Independent draws reduce Monte Carlo variance of that mean by a factor M, while the distribution across models can remain wide.

### What happens if we add independent noise of variance two?

The worked covariance has diagonal one and four and off-diagonal two. Adding $2I$ gives diagonal three and six while preserving covariance two.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Pass count | Monte Carlo precision | noisy spread | latency |

**Strength.** Reuses a dropout-trained predictor.

**Assumptions and limitations.** Stochastic spread alone is not calibrated predictive coverage. Avoid updating batch normalization at inference.

**Time and space.** M calls cost M times one forward pass. Online marginal moments require $O(H)$ storage.

## 6. Experiment

Sample inverted dropout masks for a fixed linear readout and compare sample variance with the analytic expression.

<details>
<summary>Worked solution</summary>

The empirical variance should stabilize near the theoretical value rather than approach zero.

</details>

## 7. Problem set

1. Does more sampling remove model uncertainty?
2. What happens if we add independent noise of variance two?
3. Sample inverted dropout masks for a fixed linear readout and compare sample variance with the analytic expression.

[Open the problem set](../notebooks/33_mc_dropout.ipynb) · [DeepAR](../notes/30_deepar.md) · [Gaussian Process Forecasting](../notes/32_gaussian_process.md)

Further reading · [Dropout as a Bayesian approximation](https://arxiv.org/abs/1506.02142)

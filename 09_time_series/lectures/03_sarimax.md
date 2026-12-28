# 09.1c · SARIMAX

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/03_sarimax.md) · [Lecture](../lectures/03_sarimax.md) · [Notebook](../notebooks/03_sarimax.ipynb)

**Syllabus coverage.** SARIMAX

## 1. Can a promotion schedule explain a sales jump before it happens?

The X in SARIMAX denotes exogenous inputs. The model can combine regression on known inputs with seasonal ARIMA errors. The regressors explain scheduled changes. Remaining dependence in the errors corrects forecasts.

![SARIMAX · Promotion planned and No promotion](../diagrams/03_sarimax.svg)

After day four the two scenarios differ only in their promotion indicators.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y$ | n observed responses |
| $X$ | n by k known inputs |
| $\beta$ | k coefficients |
| $u$ | correlated errors |
| $\Sigma$ | positive definite covariance of u |
| $W$ | whitening operator |

$$
y=X\beta+u,\qquad E[u\mid X]=0,\quad W^\top W=\Sigma^{-1}\tag{1}
$$

The seasonal ARIMA model describes $u$. With fixed covariance minimize $\|W(y-X\beta)\|^2$. Differentiating gives $-2X^\top\Sigma^{-1}(y-X\beta)$. In practice estimate regression and error dynamics by likelihood.

$$
X^\top\Sigma^{-1}X\hat\beta=X^\top\Sigma^{-1}y,\qquad \hat y_{T+h|T}=x_{T+h}^\top\hat\beta+\hat u_{T+h|T}\tag{2}
$$

The future row $x_{T+h}^\top$ must be known at origin $T$ or supplied by a second forecast. Intervals conditional on fixed future inputs omit uncertainty in those inputs.

## 3. A worked example

Multiply **Calendar rows** by **Effects**. Predict the dimensions of **Baseline sales** and compute its top-left entry.

![Calendar rows times Effects gives Baseline sales](../diagrams/matrix/03_sarimax.svg)

$$
\begin{bmatrix}1&0\\1&1\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}10\\5\end{bmatrix}=\begin{bmatrix}10\\15\\10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(10) + (0)(5)=10$. An intercept of ten plus a promotion contribution of five gives 10, 15, 10. Add the forecast residual separately.

### What does whitening actually change?

For regression noise $u_t=\rho u_{t-1}+e_t$ with white noise e, subtract $\rho$ times the previous observation equation from the current one. Apply the same operation to every regressor.

$$
y_t-\rho y_{t-1}=(x_t-\rho x_{t-1})^\top\beta+e_t\tag{4}
$$

At $\rho=0.6$ a constant column becomes 0.4. A promotion changing from zero to one becomes one. Filtering only the target would give the wrong regression. This conditional calculation drops the first row.

## 4. Is the promotion coefficient causal?

Only with additional identification assumptions. If promotions are scheduled during anticipated slumps, the observed relationship also reflects that scheduling decision.

### How does input error propagate?

Holding the coefficient $\beta$ fixed, let $e_x$ and $e_u$ be the input and residual forecast errors. The total error $\beta e_x+e_u$ has variance $\beta^2\operatorname{Var}(e_x)+\operatorname{Var}(e_u)+2\beta\operatorname{Cov}(e_x,e_u)$. At $\beta=5$ with independent errors and input error variance 0.04, the input adds $5^2(0.04)=1$ unit of variance.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Regression penalty | coefficient shrinkage if used | unstable correlated inputs | missed effects |

**Strength.** Calendar effects and residual patterns stay separate.

**Assumptions and limitations.** Future observed weather is unavailable at issuance. Use archived forecasts to backtest.

**Time and space.** Given whitened rows, least squares costs $O(nk^2+k^3)$ and $O(nk)$ design storage, plus error-model fitting.

## 6. Experiment

Fit a regression with AR(1) errors and a predetermined calendar flag. Compare future promotion scenarios.

<details>
<summary>Worked solution</summary>

The forecast difference should equal the fitted promotion coefficient times the input difference when residual dynamics are fixed.

</details>

## 7. Problem set

1. Is the promotion coefficient causal?
2. How does input error propagate?
3. Fit a regression with AR(1) errors and a predetermined calendar flag. Compare future promotion scenarios.

[Open the problem set](../notebooks/03_sarimax.ipynb) · [Seasonal ARIMA](../notes/02_sarima.md) · [Linear Regression on Lag Features](../notes/12_lag_regression.md)

Further reading · [Dynamic regression](https://otexts.com/fpp3/dynamic.html) · [Seasonal ARIMA](https://otexts.com/fpp3/seasonal-arima.html)

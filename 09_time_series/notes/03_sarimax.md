# 09.1c · SARIMAX

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/03_sarimax.md) · [Lecture](../lectures/03_sarimax.md) · [Notebook](../notebooks/03_sarimax.ipynb)

### 1. The Big Picture (What & Why)

**Can a promotion schedule explain a sales jump before it happens?**

The X in SARIMAX denotes exogenous inputs. The model can combine regression on known inputs with seasonal ARIMA errors. The regressors explain scheduled changes. Remaining dependence in the errors corrects forecasts.

### 2. How It Works (Intuition & Algorithm)

~~~text
Align each predictor with its release date
     |
     v
Fit regression and seasonal errors jointly
     |
     v
Supply future inputs or explicit scenarios
~~~

### 3. Visual / Diagram

![SARIMAX · Promotion planned and No promotion](../diagrams/03_sarimax.svg)

After day four the two scenarios differ only in their promotion indicators.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Calendar rows** by **Effects**. Predict the dimensions of **Baseline sales** and compute its top-left entry.

![Calendar rows times Effects gives Baseline sales](../diagrams/matrix/03_sarimax.svg)

$$
\begin{bmatrix}1&0\\1&1\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}10\\5\end{bmatrix}=\begin{bmatrix}10\\15\\10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(10) + (0)(5)=10$. An intercept of ten plus a promotion contribution of five gives 10, 15, 10. Add the forecast residual separately.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Regression penalty | coefficient shrinkage if used | unstable correlated inputs | missed effects |

**Strength.** Calendar effects and residual patterns stay separate.

**Assumptions and limitations.** Future observed weather is unavailable at issuance. Use archived forecasts to backtest.

**Time and space.** Given whitened rows, least squares costs $O(nk^2+k^3)$ and $O(nk)$ design storage, plus error-model fitting.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit a regression with AR(1) errors and a predetermined calendar flag. Compare future promotion scenarios.

**Sanity check.** The forecast difference should equal the fitted promotion coefficient times the input difference when residual dynamics are fixed.

[Open the problem set](../notebooks/03_sarimax.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is the promotion coefficient causal?**

<details>
<summary>Worked solution</summary>

Only with additional identification assumptions. If promotions are scheduled during anticipated slumps, the observed relationship also reflects that scheduling decision.

</details>

**Related topics.** [Seasonal ARIMA](../notes/02_sarima.md) · [Linear Regression on Lag Features](../notes/12_lag_regression.md)

Further reading · [Dynamic regression](https://otexts.com/fpp3/dynamic.html) · [Seasonal ARIMA](https://otexts.com/fpp3/seasonal-arima.html)

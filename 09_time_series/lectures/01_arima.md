# 09.1a · ARIMA

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/01_arima.md) · [Lecture](../lectures/01_arima.md) · [Notebook](../notebooks/01_arima.ipynb)

**Syllabus coverage.** ARIMA

## 1. Why forecast changes when the quantity we care about is a level?

A growing subscriber count may have no stable mean, while weekly changes fluctuate around a constant. An autoregressive integrated moving average (ARIMA) model predicts those changes using their own history and earlier forecast errors, then restores the original units.

![ARIMA · Observed and Forecast from week 5](../diagrams/01_arima.svg)

The last change was one. A model pulling changes toward two gradually steepens the forecast.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $B$ | lag operator with By at t equal to the preceding value |
| $d$ | number of differences |
| $x_t$ | differenced value |
| $p,q$ | autoregressive and moving-average orders |
| $\phi_i,\theta_j$ | lag coefficients |
| $c$ | intercept |
| $\epsilon_t$ | zero-mean innovation |

$$
x_t=(1-B)^dy_t,\qquad x_t=c+\sum_{i=1}^p\phi_i x_{t-i}+\epsilon_t+\sum_{j=1}^q\theta_j\epsilon_{t-j}\tag{1}
$$

Conditionally on initial values, subtract predicted terms to recover innovations in time order. For independent Gaussian innovations of fixed variance $\sigma^2$, each conditional negative log density is a constant plus $\epsilon_t^2/(2\sigma^2)$. Thus minimizing the total is least squares. With one difference, one AR lag and no MA term, stack a column of ones and lagged changes into $X$, and current changes into $z$.

$$
X^\top X\hat\beta=X^\top z,\quad\beta=(c,\phi_1)^\top,\qquad \hat y_{T+h|T}=y_T+\sum_{j=1}^h\hat x_{T+j|T}\tag{2}
$$

Set the gradient $2X^\top(X\beta-z)$ to zero to obtain the normal equations. With $d=1$, telescope $y_{T+h}-y_T=\sum_{j=1}^h x_{T+j}$ and take expectations given the history at $T$, using zero conditional means for future innovations. The final sum inverts one difference at forecast origin $T$. For higher orders maintain intermediate differences too.

## 3. A worked example

Multiply **Lag design** by **Coefficients**. Predict the dimensions of **Predicted changes** and compute its top-left entry.

![Lag design times Coefficients gives Predicted changes](../diagrams/matrix/01_arima.svg)

$$
\begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1/2\end{bmatrix}=\begin{bmatrix}3/2\\2\\5/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1/2)=3/2$. The changes are 1.5, 2 and 2.5 for three distinct inputs. Recursion instead feeds each forecast into the next row.

### How does differencing affect two-step uncertainty?

Suppose the changes have AR coefficient $\phi$ and independent innovations of variance $\sigma^2$. In the AR(1) change model with known coefficients the two change forecast errors are $\epsilon_{T+1}$ and $\phi\epsilon_{T+1}+\epsilon_{T+2}$. The level forecast error is their sum.

$$
e_2=(1+\phi)\epsilon_{T+1}+\epsilon_{T+2},\qquad \operatorname{Var}(e_2)=((1+\phi)^2+1)\sigma^2\tag{4}
$$

At $\phi=1/2$ the variance is $3.25\sigma^2$. Adding the two individual change variances alone would lose their covariance.

## 4. Why is an MA term different from a rolling average?

It weights earlier innovations. A rolling mean instead averages observed levels, which include both predictable signal and surprises.

### Where do the predicted changes settle?

For $x_{t+1}=1+0.5x_t+\epsilon_{t+1}$ solve $m=1+0.5m$ to get two. Starting at one gives expected change $2-0.5^h$ after $h$ steps.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Difference order | trend removal | persistent residuals | extra noise |

**Strength.** Separates trend from short-term dependence.

**Assumptions and limitations.** Require stationary AR dynamics after differencing and an invertible MA representation for standard identification.

**Time and space.** One conditional pass costs $O(n(p+q+1))$ time and $O(p+q+1)$ streaming state for n points.

## 6. Experiment

Fit an AR model on training differences and forecast a held-out path without updating from its actual values.

<details>
<summary>Worked solution</summary>

The first predicted level must equal the final training level plus the predicted change. Compare MAE with a last-value baseline.

</details>

## 7. Problem set

1. Why is an MA term different from a rolling average?
2. Where do the predicted changes settle?
3. Fit an AR model on training differences and forecast a held-out path without updating from its actual values.

[Open the problem set](../notebooks/01_arima.ipynb) · [Seasonal ARIMA](../notes/02_sarima.md) · [Linear Regression on Lag Features](../notes/12_lag_regression.md) · [Deseasonalisation and Differencing](../notes/48_differencing.md)

Further reading · [Forecasting Principles and Practice · ARIMA](https://otexts.com/fpp3/arima.html) · [Stationarity and differencing](https://otexts.com/fpp3/stationarity.html)

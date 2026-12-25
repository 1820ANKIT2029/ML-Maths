# 09.2a · Linear Regression on Lag Features

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/12_lag_regression.md) · [Lecture](../lectures/12_lag_regression.md) · [Notebook](../notebooks/12_lag_regression.ipynb)

### 1. The Big Picture (What & Why)

**How can a table of past values become a forecasting dataset?**

Slide a fixed window along a series. Each row contains only observations available at its origin and predicts a later target. Ordinary regression then learns a weighted combination of the lags.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose the lag order and horizon
     |
     v
Align target dates and split chronologically
     |
     v
Fit the regression and update each available window
~~~

### 3. Visual / Diagram

![Linear Regression on Lag Features · Observed and Previous value](../diagrams/12_lag_regression.svg)

Reading down the two curves gives the target and lag-one feature. The first row has no predecessor.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $y_t$ | scalar value |
| $h$ | forecast horizon |
| $p$ | window length |
| $x_t$ | p entries ending at t with newest first |
| $X$ | n centered lag rows |
| $z$ | centered targets |
| $w$ | p coefficients |

$$
x_t=(y_t,\ldots,y_{t-p+1})^\top,\qquad \hat y_{t+h|t}=b+w^\top x_t\tag{1}
$$

For ridge regression remove the training means, leaving the intercept $b$ unpenalized. Minimize $L=\|z-Xw\|^2/2+\lambda\|w\|^2/2$. Set the derivative $X^\top(Xw-z)+\lambda w$ to zero.

$$
(X^\top X+\lambda I)w=X^\top z,\qquad b=\bar y-\bar x^\top w\tag{2}
$$

Here $\bar y,\bar x$ are the training target and feature means. Positive penalty stabilizes highly correlated lags. A direct model trains separately for each horizon. A recursive model feeds forecasts back as inputs.

#### Worked example

Multiply **Lag rows** by **Weights**. Predict the dimensions of **Next estimates** and compute its top-left entry.

![Lag rows times Weights gives Next estimates](../diagrams/matrix/12_lag_regression.svg)

$$
\begin{bmatrix}3&2\\5&3\\4&5\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}11/4\\9/2\\17/4\end{bmatrix}\tag{3}
$$

The first entry is $(3)(3/4) + (2)(1/4)=11/4$. With zero intercept the first prediction is 2.75. Its feature window ends at the observation three. Including the next value five would expose the target.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window length | context available | seasonal signal omitted | collinear rows |

**Strength.** Every lag has a coefficient.

**Assumptions and limitations.** Evaluate by target date and fit all transformations on training rows. Account for label availability for longer horizons.

**Time and space.** A dense solve takes $O(np^2+p^3)$ time and $O(np)$ design storage. Prediction costs $O(p)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare ridge penalties on standardized lag columns and select by validation MAE. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

**Sanity check.** The seasonal naive forecast copies lag twelve. Examine whether shrinkage helps relative to that baseline.

[Open the problem set](../notebooks/12_lag_regression.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why can a lag train row leak across a split?**

<details>
<summary>Worked solution</summary>

A row available at day 98 with horizon five uses a label from day 103. It cannot train a model frozen on day 100.

</details>

**Related topics.** [ARIMA](../notes/01_arima.md) · [Gradient Boosting for Forecasting](../notes/13_boosting.md)

Further reading · [Lagged features for forecasting](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html) · [Time series cross-validation](https://otexts.com/fpp3/tscv.html)

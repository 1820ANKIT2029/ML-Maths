# 09.2a · Linear Regression on Lag Features

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/12_lag_regression.md) · [Lecture](../lectures/12_lag_regression.md) · [Notebook](../notebooks/12_lag_regression.ipynb)

**Syllabus coverage.** Linear Regression on lag features

## 1. How can a table of past values become a forecasting dataset?

Slide a fixed window along a series. Each row contains only observations available at its origin and predicts a later target. Ordinary regression then learns a weighted combination of the lags.

![Linear Regression on Lag Features · Observed and Previous value](../diagrams/12_lag_regression.svg)

Reading down the two curves gives the target and lag-one feature. The first row has no predecessor.

## 2. Mathematical formulation and derivation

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

Start with a training set of origins $\mathcal I$. At each origin $t$ the label is $y_{t+h}$. The ridge objective with an unpenalized intercept is

$$
L(b,w)=\tfrac12\sum_{t\in\mathcal I}(y_{t+h}-b-w^\top x_t)^2+\tfrac\lambda2\|w\|^2.
$$

Setting $\partial L/\partial b=0$ makes the training residuals sum to zero. Thus $b=\bar y-\bar x^\top w$, where the bars average the training labels and lag rows respectively. Substitution leaves centered targets $z$ and centered lag rows in $X$. Set the derivative $X^\top(Xw-z)+\lambda w$ to zero.

$$
(X^\top X+\lambda I)w=X^\top z,\qquad b=\bar y-\bar x^\top w\tag{2}
$$

Positive penalty stabilizes highly correlated lags. The notebook also scales each centered column by its training standard deviation. In that case equation (2) gives coefficients in standardized units. Divide each coefficient by its column scale before using the raw feature means to recover the intercept.

## 3. A worked example

The series begins $2,3,5,4$. The following lag rows predict observations 3, 4 and 5 in turn, with a zero intercept. If you have observed only the first two values, which predictions can you already issue from these exact rows?

![Lag rows times Weights gives Next estimates](../diagrams/matrix/12_lag_regression.svg)

$$
\begin{bmatrix}3&2\\5&3\\4&5\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}11/4\\9/2\\17/4\end{bmatrix}\tag{3}
$$

At origin 2, only the first row is available. It predicts $\hat y_{3\mid2}=11/4$. The second row uses the actual $y_3=5$, which is available at origin 3. A two-step forecast issued at origin 2 must replace that entry if it uses the same one-step model recursively.

$$
\hat y_{4\mid2}=\tfrac34(11/4)+\tfrac14(3)=45/16,\qquad
\hat y_{4\mid3}=\tfrac34(5)+\tfrac14(3)=9/2.
$$

Both forecasts target the same observation. Their difference is exactly $\tfrac34(5-11/4)$, the weight on the newest lag times the previous forecast error. Computing all rows at once does not make their inputs available at the same time.

### What if two lag columns nearly duplicate each other?

Use the eigenvectors of the centered Gram matrix $X^\top X$. In a direction with eigenvalue d the least-squares coefficient divides the projected target score by d. Ridge adds a positive penalty to that denominator.

$$
\hat w_{\lambda,j}=\frac{d_j}{d_j+\lambda}\hat w_{0,j},\qquad d_j>0\tag{4}
$$

At penalty one an eigenvalue of nine retains 90 percent of its coefficient. An eigenvalue of one ninth retains only 10 percent. Highly correlated lags produce precisely these weak directions.

## 4. Why can a lag train row leak across a split?

A row available at day 98 with horizon five uses a label from day 103. It cannot train a model frozen on day 100.

### How many labeled rows can be built?

For observations 1 through 100, a length-12 window first ends at 12. A three-step target permits origins through 97. Counting inclusively gives 86 rows.

### Twelve forecasts issued today

Number observations from 1 and assume $y_t$ arrives at the end of period $t$. Freeze the training data at period $T=168$ with $p=12$. A direct horizon-$h$ row is eligible exactly when $t-p+1\ge1$ and $t+h\le T$. Its origin therefore satisfies

$$
p\le t\le T-h,\qquad n_h=\max(0,T-h-p+1).
$$

There are 156 training rows for $h=1$ and 145 for $h=12$. A row ending at 157 with a twelve-step target would require observation 169. A chronological split by origin alone can therefore leak a label.

At the end of period 168 the team wants a forecast for every period from 169 through 180. Consider three ways to predict the last one.

| Method | Inputs used to predict period 180 | Issue time |
|---|---|---|
| Direct, horizon 12 | Actuals $y_{168},\ldots,y_{157}$ using the horizon-12 coefficients | 168 |
| Recursive, 12 applications | Forecasts $\hat y_{179\mid168},\ldots,\hat y_{169\mid168}$ and actual $y_{168}$ on the last call | 168 |
| Rolling, one step | Actuals $y_{179},\ldots,y_{168}$ using the one-step coefficients | 179 |

To compare the first two systems, evaluate both on the same origins and horizons. Keep all preprocessing and model parameters fixed during each forecast block. Replacing a forecast by the corresponding actual before the block ends changes the question. The notebook measures the third protocol.

**Availability test.** Change every recorded value after 168 and repeat the forecast issued at 168. Neither its coefficients nor any of its twelve predictions should change. Its evaluation errors can change because the outcomes changed.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window length | context available | seasonal signal omitted | collinear rows |

**Strength.** Every lag has a coefficient.

**Assumptions and limitations.** Evaluate by target date and fit all transformations on training rows. Account for label availability for longer horizons.

**Time and space.** A dense solve takes $O(np^2+p^3)$ time and $O(np)$ design storage. Prediction costs $O(p)$.

## 6. Experiment

Compare ridge penalties on standardized lag columns and select by validation MAE. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

<details>
<summary>Worked solution</summary>

The seasonal naive forecast copies lag twelve. Examine whether shrinkage helps relative to that baseline.

</details>

## 7. Problem set

1. Suppose measurements arrive two periods late. At the end of 168, identify the most recent complete lag window and the horizon needed to forecast period 180. Recompute the eligible training origins.
2. For the two-lag example, derive the three-step recursive forecast and identify the coefficient multiplying the first forecast error in the difference from a rolling one-step forecast.
3. Change the notebook to issue twelve-step blocks at origins 168, 180 and 192 for validation. Compare direct, recursive and seasonal naive forecasts with the same available history. After fixing the choice, evaluate at origins 204, 216 and 228. Report MAE by horizon and include an availability test at each origin.

[Open the problem set](../notebooks/12_lag_regression.ipynb) · [ARIMA](../notes/01_arima.md) · [Gradient Boosting for Forecasting](../notes/13_boosting.md)

Further reading · [Lagged features for forecasting](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html) · [Time series cross-validation](https://otexts.com/fpp3/tscv.html)

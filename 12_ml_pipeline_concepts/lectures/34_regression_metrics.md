# 12.11b · Regression Errors and Units

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/34_regression_metrics.md) · [Lecture](../lectures/34_regression_metrics.md) · [Notebook](../notebooks/34_regression_metrics.ipynb)

**Syllabus coverage.** Regression (13 metrics)

## 1. Would you prefer four misses of two units or a single miss of six?

Absolute error charges per unit. Squared error charges disproportionately for large misses. Specify the business consequence and target scale before selecting a loss.

![Regression Errors and Units · Doubling a residual doubles absolute loss and quadruples squared loss. Both ignore its direction.](../diagrams/34_regression_metrics.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y,\hat y$ | n-vectors of truth and predictions |
| $e$ | signed residual vector |
| $W$ | diagonal matrix of nonnegative observation weights w summing to one |
| $\bar y$ | unweighted target mean |
| $\mathbf1$ | vector of n ones |

$$
e=y-\hat y,\quad \mathrm{MAE}=\sum_i w_i|e_i|,\qquad \mathrm{RMSE}=\sqrt{e^\top We}\tag{1}
$$

The quadratic form multiplies each squared residual by its weight. Taking the square root restores the units of y. With uniform weights, compare squared error to a constant equal to the evaluation mean.

$$
R^2=1-\frac{e^\top e}{(y-\bar y\mathbf1)^\top(y-\bar y\mathbf1)}\tag{2}
$$

Negative values mean the predictions lose to that constant in squared error. A constant target makes the ratio undefined. Use a separate deployable baseline fitted on training data for an operational comparison.

## 3. A worked example

Multiply **Errors by model** by **Uniform weights**. Predict the shape of **Mean absolute errors** and compute its top-left entry.

![Errors by model times Uniform weights gives Mean absolute errors](../diagrams/matrix/34_regression_metrics.svg)

$$
\begin{bmatrix}2&2&2&2\\0&0&0&6\end{bmatrix}\quad\times\quad\begin{bmatrix}1/4\\1/4\\1/4\\1/4\end{bmatrix}=\begin{bmatrix}2\\3/2\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1/4) + (2)(1/4) + (2)(1/4) + (2)(1/4)=2$. All errors here are nonnegative. The second model wins by MAE, 1.5 versus 2. Squaring before averaging gives RMSE 3 versus 2, reversing the order.

### Why does squared error target a mean?

For a random outcome Y with finite variance, write the error around its mean m. The expected cross term disappears for constant prediction a.

$$
\mathbb E[(Y-a)^2]=\operatorname{Var}(Y)+(m-a)^2\tag{4}
$$

The minimum occurs at a equal to m. Conditioning on features gives the conditional mean.

## 4. Does zero mean error imply good predictions?

No. Equal overestimates and underestimates cancel, even if every prediction misses by a large amount.

### What does absolute loss target?

A median. Moving a prediction right increases loss on observations to its left and decreases loss on those to its right. At a median neither side has a strict majority. For ties, see the [absolute-error subgradient argument](04_missing_values.md).

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Huber transition | where loss becomes linear | less sensitivity to moderate residuals | extremes dominate |

**Strength.** Reporting units makes error easier to interpret.

**Assumptions and limitations.** Averages can conceal poor predictions in critical subgroups.

**Time and space.** Streaming MAE and RMSE need $O(n)$ time and $O(1)$ extra space per model.

| Method or check | How to use it |
|---|---|
| **MAE** | Average absolute deviations. |
| **MSE** | Average squared deviations. |
| **RMSE** | Restore original units after averaging squares. |
| **Median absolute error** | Describe a typical magnitude robustly. |
| **Maximum error** | Inspect the worst absolute miss. |
| **Mean error** | Monitor signed bias. |
| **MAPE** | Average percentage errors only with meaningful nonzero denominators. |
| **sMAPE** | Divide twice absolute error by the sum of absolute values and document zero pairs. |
| **MSLE** | Square differences in log-one-plus space for nonnegative values. |
| **RMSLE** | Take the square root of MSLE. |
| **R squared** | Compare with an evaluation mean. |
| **Explained variance** | Compare centered residual variance to target variance, ignoring constant offsets. |
| **Pinball loss** | Penalize the two error directions differently for quantiles. |

## 6. Experiment

Move a single prediction farther from its target. Compare MAE, RMSE and the mean signed residual.

<details>
<summary>Worked solution</summary>

Check that the ordering of models flips at different error sizes for the two losses.

</details>

## 7. Problem set

1. Does zero mean error imply good predictions?
2. What does absolute loss target?
3. Move a single prediction farther from its target. Compare MAE, RMSE and the mean signed residual.

[Open the problem set](../notebooks/34_regression_metrics.ipynb) · [Problem Definition and Decision Costs](../notes/01_problem_definition.md) · [Bias, Variance and Modern Learning Curves](../notes/46_bias_variance.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) · [Linear](https://scikit-learn.org/stable/modules/linear_model.html)

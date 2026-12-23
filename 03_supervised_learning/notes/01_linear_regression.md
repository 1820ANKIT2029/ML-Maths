# 03.1a Linear Regression

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/01_linear_regression.md) · [Worked matrix example](../lectures/01_linear_regression.md#worked-matrix-example) · [Colab notebook](../notebooks/01_linear_regression.ipynb)

### 1. The Big Picture (What & Why)

**How much does delivery time change for each extra kilometre?**

- **What is it?** Linear regression predicts a number by adding up a starting value and a weighted contribution from each input. It chooses the line or plane with the smallest sum of squared errors.
- **Why do we use it?** A single average ignores distance. A fitted line can estimate the extra time per kilometre while accounting for other inputs.
- **Real-World Analogy:** A taxi fare has a starting fee and a rate per kilometre.
- **Best Used For:** Continuous targets in small or medium tables, such as trip time from distance and traffic.

### 2. How It Works (Intuition & Algorithm)

1. Place one trip per row and add a constant column.
2. Choose slopes and an intercept to reduce vertical errors together.
3. Solve the least-squares system and substitute a new trip's features.

### 3. Visual / Diagram

```text
distance x -> row [1, x] -> dot with [intercept, slope] -> time
At x = 2:  [1, 2] dot [-1, 2.5] = 4
           actual 3 - fitted 4 = residual -1
```

![The fitted line predicts 1.5, 4 and 6.5 minutes for three trips that took 2, 3 and 7 minutes. Vertical segments show residuals.](../diagrams/01_linear_regression.svg)

*At 2 km the observed time is one minute below the line. Its residual is −1, and its contribution to squared error is 1.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ x_i$ | $n\times d,\ d\times1$ | $n$ trips, $d$ measured features per trip. Row $i$ of $X$ is $x_i^\top$. |
| $y_i,\ \hat y_i,\ r_i$ | $1$ | Observed time, predicted time and their signed difference $y_i-\hat y_i$. |
| $b,\ w$ | $1,\ d\times1$ | Fixed delay and slopes. With distance alone, $w$ has units of minutes per kilometre. |
| $A,\ \theta$ | $n\times(d+1),\ (d+1)\times1$ | Append the inputs to a column of ones, then stack $b$ above $w$. A hat marks a fitted quantity such as $\hat\theta$. |
| $J,\ \nabla_\theta J$ | $1,\ (d+1)\times1$ | Total loss and its derivatives with respect to the coefficients. |

**Model / Hypothesis Equation (Normal Form):** $\hat y_i=b+x_i^\top w$, with intercept $b$ and slopes $w$ stacked in $\theta$.

Write $A=[\mathbf1_n,X]$ and $\theta=(b,w^\top)^\top$. For $r=y-A\theta$, the loss is $J=\frac12\sum_i r_i^2$.

**Loss / Objective Function:** $J$ is half the sum of squared residuals. The factor of two cancels when differentiating.

**How the equations follow**

For one trip, $x_i^\top w=\sum_{j=1}^d x_{ij}w_j$ adds the minutes attributed to each feature. The leading 1 in $A$ adds $b$ exactly once. Stack all the trip predictions to obtain $A\theta$.

Changing coefficient $\theta_j$ by a small amount changes prediction $i$ in proportion to $A_{ij}$. Since $\partial r_i/\partial\theta_j=-A_{ij}$, the chain rule gives

$$
\frac{\partial J}{\partial\theta_j}=\sum_{i=1}^n r_i(-A_{ij}),\qquad \nabla_\theta J=-A^\top(y-A\theta).\tag{1}
$$

At a minimum, no single coefficient can lower the loss by moving a little. Setting all these derivatives to zero yields the normal equations.

**Matrix form**

$$
\hat y=A\theta,\quad r=y-A\theta,\quad J=\tfrac12 r^\top r\tag{2}
$$

$$
\nabla J=-A^\top r=0\quad\Longrightarrow\quad (A^\top A)\hat\theta=A^\top y\tag{3}
$$

Each coordinate of $A^\top r$ is $\sum_i A_{ij}r_i$. If a column still aligns with the residual, shifting its weight reduces squared error. At the optimum every such inner product vanishes.

**Optimization / Update Rule:** The normal equations characterize the minimum. For numerical stability, solve least squares directly with QR or SVD on $A$. The minimum-norm answer is $A^+y$, where $+$ denotes the pseudoinverse.

**Worked example**

$$
A=\begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\quad y=\begin{bmatrix}2\\3\\7\end{bmatrix}\tag{4}
$$

$$
\begin{bmatrix}3&6\\6&14\end{bmatrix}\begin{bmatrix}b\\w\end{bmatrix}=\begin{bmatrix}12\\29\end{bmatrix}\quad\Longrightarrow\quad \hat\theta=\begin{bmatrix}-1\\2.5\end{bmatrix}\tag{5}
$$

Subtract twice the first equation from the second to get $2w=5$. The first gives $b=-1$. At 4 km the row $[1,4]$ gives 9 minutes. Full column rank gives unique coefficients. A direct least-squares solve avoids explicit matrix inversion.

**Trace one matrix entry**

![Check both normal equations. Aᵀ (2 by 3) times Residual r (3 by 1) gives Aᵀr (2 by 1). Row 2, column 1 gives 0.](../diagrams/matrix/01_linear_regression.svg)

The second entry tests whether changing the slope could improve the fit.

**Key Assumptions:** A linear conditional mean and zero conditional mean noise justify the slope interpretation. Unique coefficients need independent columns. Gaussian errors are optional for fitting.

#### Further analysis

**Should a noisy trip count as much as a precise one?**

Two trips at the same distance take 10 and 16 minutes. Independent timing errors have variances 1 and 4. Derive a common estimate under Gaussian noise and compare it with ordinary least squares.

<details>
<summary>Worked argument</summary>

Suppose trip $i$ has known error variance $\sigma_i^2>0$. Its Gaussian negative log likelihood contributes $(y_i-a_i^\top\theta)^2/(2\sigma_i^2)$ plus a term independent of the fit. Here $a_i^\top$ is row $i$ of the design $A$. Define the diagonal precision matrix $W$ by $W_{ii}=1/\sigma_i^2$.

$$
J=\tfrac12(y-A\theta)^\top W(y-A\theta),\qquad A^\top WA\hat\theta=A^\top Wy.\tag{6}
$$

To see the second equality, apply ordinary least squares to $W^{1/2}A$ and $W^{1/2}y$. Each row is divided by its standard deviation. At the solution the residual is orthogonal to every design column under the weighted inner product.

For a common mean the design is a column of ones. The precise reading receives four times the weight, so the estimate is $(4\cdot10+16)/5=11.2$. The ordinary mean is 13. Reliability weights describe measurement uncertainty. Weighting observations by proximity to a particular query would instead give a local fit.

</details>

[Full lecture and related problem](../lectures/01_linear_regression.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| fit_intercept (off / on) | Baseline at zero | Off forces the origin | On adds a free offset |
| Feature count | Available slopes | Misses important effects | Unstable with redundant columns |

Ordinary least squares has no penalty strength. These choices change the design matrix.

**Strengths (Pros):**

- Slopes have units
- Fast predictions

**Weaknesses (Cons):**

- Sensitive to large errors
- Misses curvature without new features

**Time & Space Complexity:** QR for $n\ge d$ takes $O(nd^2)$ time and $O(nd)$ storage. One prediction takes $O(d)$ time with $O(d)$ coefficients.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Encode categories and impute missing values within each training fold. Scaling is optional for ordinary least squares.

**Sanity Check:** Compare test MAE with a training-median baseline. Curved residuals versus fitted values suggest a missing nonlinear term.

**Before the experiment.** If you rotate the line about the sample mean, where will total squared error be smallest?

**Practice:** [Open the Colab notebook](../notebooks/01_linear_regression.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** A small residual sum can hide large errors that cancel. Inspect squared or absolute errors.
- **Related Topics:** [Ridge Regression (L2)](02_ridge_regression.md) · [Polynomial Regression](07_polynomial_regression.md) · [Bayesian Linear Regression](08_bayesian_linear_regression.md)

#### Problems

1. Why does the fitted line pass through the sample means?
2. Two trips at the same distance take 10 and 16 minutes. Independent timing errors have variances 1 and 4. Derive a common estimate under Gaussian noise and compare it with ordinary least squares.
3. Fit the common mean by scaling the design and response. Verify the weighted normal equation and compare both fits under the weighted loss.

<details>
<summary>Check your reasoning</summary>

The first column of $A$ gives $\mathbf1^\top r=0$. Thus $\bar y=b+w\bar x$ for a one-feature fit with an intercept.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/01_linear_regression.ipynb)

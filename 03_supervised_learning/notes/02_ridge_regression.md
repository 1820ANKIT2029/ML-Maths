# 03.1b Ridge Regression (L2)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/02_ridge_regression.md) · [Worked matrix example](../lectures/02_ridge_regression.md#worked-matrix-example) · [Colab notebook](../notebooks/02_ridge_regression.ipynb)

### 1. The Big Picture (What & Why)

**If two sensors carry almost the same signal, why can a small penalty stabilize their coefficients?**

- **What is it?** Ridge fits a line while charging extra for large coefficients. This keeps small changes in the data from causing large swings in the fitted slopes.
- **Why do we use it?** When two sensors measure the same thing, least squares can give them huge opposing slopes. A penalty on slope size stabilizes predictions.
- **Real-World Analogy:** Share a load across several supports to keep any one support from bearing too much.
- **Best Used For:** Continuous targets with many overlapping numeric predictors, such as demand from correlated weather readings.

### 2. How It Works (Intuition & Algorithm)

1. Center the training columns and target.
2. Charge for both residuals and large slopes.
3. Solve the stabilized system and restore the training mean for new rows.

### 3. Visual / Diagram

```text
two identical inputs: x1 = x2 = 10
weights [3, -1] -> prediction 20 -> squared length 10
weights [1,  1] -> prediction 20 -> squared length  2 (preferred)
```

![Weights 1 and 1 or 101 and −99 give equal predictions for identical probes. A small drift in one probe changes the second prediction much more.](../diagrams/02_ridge_regression.svg)

*Both rules predict 20 when both probes read 10. A drift of 0.1 reveals how differently the rules behave.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $n$ is the number of training examples and $d$ counts predictor columns before adding an intercept.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ y$ | $n\times d,\ n\times1$ | Features and targets after subtracting their training means $\bar x,\bar y$. |
| $x_i,\ w,\ b$ | $d\times1,\ d\times1,\ 1$ | Original feature vector, learned slopes and offset on the original scale. |
| $G=X^\top X,\ I_d$ | $d\times d$ | The Gram matrix records feature inner products. The identity has ones on its diagonal and zeros elsewhere. |
| $\lambda,\ J$ | $1$ | Penalty strength and total cost. $\Vert w\Vert _2^2=\sum_j w_j^2$ measures the squared length of the slopes. |
| $r=y-Xw$ | $n\times1$ | Remaining errors on the centered data. |

**Model / Hypothesis Equation (Normal Form):** $\hat y_i=b+x_i^\top w$ with $b=\bar y-\bar x^\top w$ from the original training means.

**Loss / Objective Function:** $J$ trades squared residuals for the squared length of the slope vector. $\lambda$ is the nonnegative penalty strength, called alpha in Ridge.

**How the equations follow**

Centering makes the best offset zero on the transformed data. On the original scale the fitted plane passes through $(\bar x,\bar y)$, which recovers $b$.

The squared-error gradient is $-X^\top r$. Differentiating the penalty adds $\lambda w$. Setting their sum to zero moves the penalty into the diagonal of the linear system.

$$
Gv=sv\quad\Longrightarrow\quad(G+\lambda I_d)v=(s+\lambda)v.\tag{1}
$$

Here $v$ is a feature direction and $s$ its eigenvalue. When two columns nearly duplicate each other, their difference has tiny $s$. Dividing by $s+\lambda$ limits how much a small measurement error can change that part of the fit.

**Matrix form**

$$
J=\tfrac12\|y-Xw\|_2^2+\tfrac\lambda2 w^\top w\tag{2}
$$

$$
X^\top(Xw-y)+\lambda w=0\quad\Longrightarrow\quad(X^\top X+\lambda I_d)w=X^\top y\tag{3}
$$

Compare with ordinary least squares. At the optimum $X^\top r=\lambda w$, so aligning a feature with the residual is acceptable when improving the fit would require a larger weight. The scale of $\lambda$ here assumes a sum of squares.

**Optimization / Update Rule:** Solve the shifted system above. For $\lambda>0$, every eigenvalue of the Gram matrix increases by $\lambda$, making the system invertible.

**Worked example**

$$
X=\begin{bmatrix}-1&-1\\1&1\end{bmatrix},\quad y=\begin{bmatrix}-3\\3\end{bmatrix},\quad\lambda=2\tag{4}
$$

$$
\begin{bmatrix}4&2\\2&4\end{bmatrix}w=\begin{bmatrix}6\\6\end{bmatrix}\quad\Longrightarrow\quad w=\begin{bmatrix}1\\1\end{bmatrix}\tag{5}
$$

The two features are identical. Subtracting the equations gives $2(w_1-w_2)=0$, so the solution shares the signal equally. With no penalty any weights summing to 3 fit perfectly. Restore the intercept as $\bar y-\bar x^\top w$.

**Trace one matrix entry**

![Two identical features and a diagonal penalty. G + 2I (2 by 2) times Weights w (2 by 1) gives Xᵀy (2 by 1). Row 1, column 1 gives 6.](../diagrams/matrix/02_ridge_regression.svg)

The 4 contains the original diagonal entry 2 plus the penalty 2. The cross term stays at 2.

**Key Assumptions:** A linear mean is plausible and many small effects may matter. Put comparable penalties on comparable units.

#### Further analysis

**How many directions does a ridge fit really use?**

Show that each singular direction contributes a fractional degree of freedom. Evaluate the sum for singular values 3 and 1 and penalty 3.

<details>
<summary>Worked argument</summary>

Use a centered design $X=U\Sigma V^\top$ with singular values $s_j$. Penalize all slopes by $\lambda\|w\|^2/2$ with a half-sum squared loss. Substitution in the fitted vector $Hy$ gives

$$
H=X(X^\top X+\lambda I)^{-1}X^\top=U\operatorname{diag}\left(\frac{s_j^2}{s_j^2+\lambda}\right)U^\top.\tag{6}
$$

Since $H_{ii}=\partial\hat y_i/\partial y_i$, its trace measures total sensitivity to the observed responses. Here it is $9/12+1/4=1$. The fit still uses both directions. An independently fitted, unpenalized intercept adds one further degree of freedom for centered features.

</details>

[Full lecture and related problem](../lectures/02_ridge_regression.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| alpha | L2 strength | Fit remains noisy | Slopes approach zero |
| fit_intercept | Free offset | Off biases uncentered fits | On frees the baseline |

**Strengths (Pros):**

- Handles dependent columns
- Retains weak joint signals

**Weaknesses (Cons):**

- Introduces shrinkage bias
- Rarely removes features

**Time & Space Complexity:** Dense primal fitting takes $O(nd^2+d^3)$ time and $O(d^2)$ extra space. Predict in $O(d)$ time with $O(d)$ coefficients.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot validation MAE and coefficient norm against alpha. The norm should fall or stay flat as alpha rises.

**Before the experiment.** Hold the sensor data fixed. How do the two fitted coefficients change as the penalty grows?

**Practice:** [Open the Colab notebook](../notebooks/02_ridge_regression.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Penalizing a column of ones shrinks the intercept. Let the estimator fit it separately.
- **Related Topics:** [Linear Regression](01_linear_regression.md) · [Lasso Regression (L1)](03_lasso_regression.md) · [Elastic Net Regression](04_elastic_net.md)

#### Problems

1. Why does adding a positive diagonal fix singularity?
2. Show that each singular direction contributes a fractional degree of freedom. Evaluate the sum for singular values 3 and 1 and penalty 3.
3. Build the prediction operator by solving a matrix system. Compare its trace with the sum of spectral shrinkage factors.

<details>
<summary>Check your reasoning</summary>

For any nonzero $v$, the new quadratic form is $\|Xv\|^2+\lambda\|v\|^2>0$ when $\lambda>0$. No direction has zero curvature.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/02_ridge_regression.ipynb)

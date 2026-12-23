# 03.1i · Generalized Linear Models (GLM)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/09_generalized_linear_models.md) · [Worked matrix example](../lectures/09_generalized_linear_models.md#worked-matrix-example) · [Colab notebook](../notebooks/09_generalized_linear_models.ipynb)

### 1. The Big Picture (What & Why)

**How do we predict a nonnegative number of arrivals per hour?**

- **What is it?** A generalized linear model connects a straight-line score to the expected value of a target such as an event count or a yes-or-no outcome.
- **Why do we use it?** A least-squares line can predict negative counts. A log link gives positive rates and multiplicative effects.
- **Real-World Analogy:** Each extra hour of advertising multiplies an expected order rate by a fixed factor.
- **Best Used For:** Counts per equal time window, binary responses or positive continuous outcomes with a suitable family and link.

### 2. How It Works (Intuition & Algorithm)

1. Select a distribution for the response and a link for its mean.
2. Form a linear score and invert the link.
3. Fit by likelihood and return means on the original scale.

### 3. Visual / Diagram

```text
features -> linear score -> inverse link -> expected count
              log(3)     ->     exp      ->       3
```

![The Poisson inverse link converts scores −log 2, 0, log 2 and twice log 2 into means of 0.5, 1, 2 and 4.](../diagrams/09_generalized_linear_models.svg)

*A score of zero gives an expected count of one. Equal changes on the horizontal axis correspond to equal ratios on the vertical axis.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $n$ counts observed time windows and $d$ counts columns including the intercept. The slope penalty excludes the intercept.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ w$ | $n\times d,\ d\times1$ | Design with an intercept and coefficients. The $i$th row is $x_i^\top$. |
| $y_i,\ \mu_i$ | $1$ | Observed count and its conditional expectation $E[Y_i\mid x_i]$. |
| $\eta,\ \mu$ | $n\times1$ | Linear scores $Xw$ and positive means. The link $g$ maps each mean to its score. |
| $L,\ \nabla L,\ H$ | $1,\ d\times1,\ d\times d$ | Summed negative log likelihood, its gradient and its matrix of second derivatives. |
| $\Delta,\ \alpha$ | $d\times1,\ 1$ | Newton correction and optional penalty strength. $\mathbf1_n$ means a column of $n$ ones. |

**Model / Hypothesis Equation (Normal Form):** $g(E[Y_i\mid x_i])=x_i^\top w$. The link $g$ maps a conditional mean to a score. Here $g=\log$ and $y_i$ counts events.

**Loss / Objective Function:** $L$ sums Poisson negative log likelihoods up to constants. PoissonRegressor minimizes $L/n+\alpha\|w_{\rm slopes}\|^2/2$, with L2 strength $\alpha$.

**How the equations follow**

For a count $y_i$, the Poisson probability is $e^{-\mu_i}\mu_i^{y_i}/y_i!$. Here $y_i!$ is the factorial of the count. The negative log probability is $\mu_i-y_i\log\mu_i+\log(y_i!)$. The last term cannot change the fitted slopes.

$$
\ell_i=e^{\eta_i}-y_i\eta_i,\qquad\frac{\partial\ell_i}{\partial\eta_i}=\mu_i-y_i,\qquad\frac{\partial^2\ell_i}{\partial\eta_i^2}=\mu_i.\tag{1}
$$

Multiply the first derivative by $x_i$ and the second by $x_ix_i^\top$ and sum over observations. A one-unit increase in feature $j$ adds $w_j$ to the log mean, multiplying the predicted count by $e^{w_j}$.

**Matrix form**

$$
\eta=Xw,\quad \mu=\exp(\eta),\quad L=\mathbf1^\top\mu-y^\top\eta\tag{2}
$$

$$
\nabla L=X^\top(\mu-y),\qquad H=X^\top\operatorname{diag}(\mu)X\tag{3}
$$

The general GLM mean is $\mu=g^{-1}(Xw)$. Here the response is Poisson with a log link, so $d\mu_i/d\eta_i=\mu_i$. This makes high-mean observations contribute more curvature.

**Optimization / Update Rule:** Here $\mathbf1$ is a vector of ones and $\operatorname{diag}(\mu)$ places the means on the diagonal. For unpenalized Newton steps solve $H\Delta=-\nabla L$ using the Hessian $H$ above and add $\Delta$ to $w$. The notebook’s quick fit uses a quasi-Newton solver.

**Worked example**

$$
X=\begin{bmatrix}1&1\\1&2\end{bmatrix},\quad w=\begin{bmatrix}0\\\log 2\end{bmatrix},\quad y=\begin{bmatrix}2\\3\end{bmatrix}\tag{4}
$$

$$
\mu=\begin{bmatrix}2\\4\end{bmatrix},\quad \nabla L=\begin{bmatrix}1&1\\1&2\end{bmatrix}\begin{bmatrix}0\\1\end{bmatrix}=\begin{bmatrix}1\\2\end{bmatrix}\tag{5}
$$

The first row fits exactly. The other row overpredicts by one, so its feature vector is the full gradient. A one-unit feature increase doubles the expected count in this model.

**Trace one matrix entry**

![Build the Poisson Hessian. Xᵀ (2 by 2) times Weighted design (2 by 2) gives Hessian H (2 by 2). Row 2, column 2 gives 18.](../diagrams/matrix/09_generalized_linear_models.svg)

The slope curvature is 18 because the second row has both a larger expected count and a larger feature value.

**Key Assumptions:** Independent observations, correct mean link and comparable exposure. Poisson variance equals the mean under the full distribution model.

#### Further analysis

**How do we compare counts observed for different lengths of time?**

Two shops report 2 orders in one hour and 12 orders in three hours. Derive a shared Poisson rate and explain why averaging the two rates gives a different answer.

<details>
<summary>Worked argument</summary>

Let $t_i>0$ be exposure, $y_i$ the count, and $e^b$ a shared hourly rate. Then $\mu_i=t_i e^b$ and $\log\mu_i=b+\log t_i$. The last term is an offset whose coefficient is fixed at one.

$$
\ell(b)=\sum_i[y_i(b+\log t_i)-t_i e^b-\log(y_i!)],\qquad \ell'(b)=\sum_i(y_i-t_i e^b).\tag{6}
$$

Setting the score to zero gives 14 orders over 4 hours, or 3.5 per hour. The ordinary mean of 2 and 4 is 3 because it assigns the same weight to a one-hour observation and a three-hour observation. Negative curvature $-\sum_i\mu_i$ confirms the maximum.

</details>

[Full lecture and related problem](../lectures/09_generalized_linear_models.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| alpha | L2 strength | Noisy effects | Rates too similar |
| max_iter | Optimization budget | Unfinished fit | Greater runtime ceiling |

**Strengths (Pros):**

- Respects the response range
- Coefficients have rate interpretations

**Weaknesses (Cons):**

- Wrong link biases predictions
- Overdispersion distorts intervals

**Time & Space Complexity:** A gradient pass takes $O(nd)$ time and $O(n+d)$ extra space. One prediction needs $O(d)$ time and $O(d)$ coefficients.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator. Use nonnegative counts over equal exposures here.

**Sanity Check:** Compare held-out Poisson deviance with a constant training mean. Inspect residual spread across predicted rates.

**Before the experiment.** At the same fitted mean, how does a count of zero differ from a count of eight in its effect on the fit?

**Practice:** [Open the Colab notebook](../notebooks/09_generalized_linear_models.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** The log of an expected count differs from the expected log count. Zero counts are valid training targets.
- **Related Topics:** [Logistic Regression](05_logistic_regression.md) · [IRLS (Iteratively Reweighted Least Squares)](10_irls.md) · [NGBoost (Natural Gradient Boosting)](39_ngboost.md)

#### Problems

1. What changes when a count covers twice as long a time window?
2. Two shops report 2 orders in one hour and 12 orders in three hours. Derive a shared Poisson rate and explain why averaging the two rates gives a different answer.
3. Solve for the shared rate by maximizing the likelihood. Check the score and compare with the unweighted average of rates.

<details>
<summary>Check your reasoning</summary>

For a constant rate, add $\log 2$ to the log mean as a known exposure offset. This doubles the expected count without changing the coefficients.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/09_generalized_linear_models.ipynb)

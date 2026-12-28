# 03.1d · Elastic Net Regression

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/04_elastic_net.md) · [Worked matrix example](../lectures/04_elastic_net.md#worked-matrix-example) · [Colab notebook](../notebooks/04_elastic_net.ipynb)

### 1. The Big Picture (What & Why)

**Can a model discard noise yet share weight between similar sensors?**

- **What is it?** Elastic net combines two ways of simplifying a line. It can drop weak inputs and spread weight across similar ones.
- **Why do we use it?** Lasso can choose one of several near-duplicate inputs arbitrarily. Adding a squared penalty encourages related inputs to share weight.
- **Real-World Analogy:** A team has an entry requirement and a limit on how much work any member should carry.
- **Best Used For:** Wide regression tables with groups of related measurements, such as spectral bands.

### 2. How It Works (Intuition & Algorithm)

1. Standardize columns and center the response.
2. For each slope, subtract the other features' fitted effects from its signal.
3. Threshold the remainder, shrink it further, repeat and score new rows.

### 3. Visual / Diagram

```text
partial signal 3 -> threshold by 1 -> 2
                 -> divide by (1 + 1) -> slope 1
```

![The coefficient for alignment 0.3 reaches zero at a mixing fraction of 0.3. An alignment of 2 produces a constant coefficient of 1. The coefficient for 3 rises.](../diagrams/04_elastic_net.svg)

*With total penalty and column mean square both equal to 1, the middle curve stays flat because its numerator and denominator are both 2 − ρ.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. There are $n$ rows and $d$ predictors. Indices $j,k$ name predictor columns.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ y$ | $n\times d,\ n\times1$ | Centered feature matrix and target vector. Training means restore $b=\bar y-\bar x^\top w$. |
| $x_i,\ w$ | $d\times1$ | One input and its matching slopes. $w_j$ multiplies feature $j$. |
| $G,\ c$ | $d\times d,\ d\times1$ | $G_{jk}$ measures overlap between columns $j,k$. $c_j$ measures alignment of column $j$ with the target. |
| $\lambda,\ \rho$ | $1$ | Total penalty and the share devoted to absolute values. The other share $1-\rho$ penalizes squared slopes. |
| $S_t(u)$ | $1$ | Soft threshold, retaining the sign of $u$ and reducing its magnitude by $t$ down to zero. |

**Model / Hypothesis Equation (Normal Form):** $\hat y_i=b+x_i^\top w$, with free offset $b$ and slope vector $w$.

Define $G=X^\top X/n$, $c=X^\top y/n$ and $S_t(u)=\operatorname{sign}(u)\max(|u|-t,0)$.

**Loss / Objective Function:** $J$ combines squared loss, absolute slopes for selection and squared slopes for stabilization. The endpoints $\rho=0,1$ give ridge and lasso forms under this scaling.

**How the equations follow**

To update $w_j$, subtract the alignment already explained by the other slopes. Call what remains $u_j=c_j-\sum_{k\ne j}G_{jk}w_k$. The one-coordinate objective for a trial slope $v$ is

$$
J_j(v)=\tfrac12[G_{jj}+\lambda(1-\rho)]v^2-u_jv+\lambda\rho|v|+\text{constant}.\tag{1}
$$

Drop constant columns after centering so $G_{jj}>0$. When $\lambda\rho>0$, the absolute term has a corner at zero, so $|u_j|\le\lambda\rho$ removes the feature. Otherwise the slope satisfies $[G_{jj}+\lambda(1-\rho)]v=u_j-\lambda\rho\,\mathrm{sign}(u_j)$. This explains the threshold in the numerator and the shrinkage in the denominator.

**Matrix form**

$$
J=\tfrac1{2n}\|y-Xw\|^2+\lambda\rho\|w\|_1+\tfrac{\lambda(1-\rho)}2\|w\|^2\tag{2}
$$

$$
w_j\leftarrow\frac{S_{\lambda\rho}(c_j-\sum_{k\ne j}G_{jk}w_k)}{G_{jj}+\lambda(1-\rho)}\tag{3}
$$

The numerator tests the contribution left after other columns have explained their share. The denominator adds curvature. For standardized, orthogonal features $G=I_d$, so every coordinate can be updated independently.

**Optimization / Update Rule:** Cycle through the coordinates above. The notebook’s quick fit uses alpha for $\lambda$ and l1_ratio for $\rho$. Positive L2 curvature makes the slope solution unique even with duplicate predictors.

**Worked example**

$$
G=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad c=\begin{bmatrix}3\\0.3\end{bmatrix},\quad \lambda=1,\quad\rho=0.5\tag{4}
$$

$$
w=\frac1{1.5}\begin{bmatrix}3-0.5\\0\end{bmatrix}=\begin{bmatrix}5/3\\0\end{bmatrix}\tag{5}
$$

The weak coordinate falls below the threshold. The strong coordinate first loses 0.5 and then divides by 1.5. Off-diagonal entries of $G$ would couple the two updates.

**Trace one matrix entry**

![Solve the post-threshold system. G + 0.5 I (2 by 2) times Weights w (2 by 1) gives Thresholded c (2 by 1). Row 1, column 1 gives 5/2.](../diagrams/matrix/04_elastic_net.svg)

The diagonal multiplies the surviving first weight by 1.5. Thresholding happened before this solve.

**Key Assumptions:** The response is approximately linear with sparse groups of effects. Units should be comparable before penalization.

#### Further analysis

**Why do correlated features tend to receive similar weights?**

Bound the difference of two nonzero, same-sign elastic net coefficients using the residual norm and the distance between their feature columns.

<details>
<summary>Worked argument</summary>

Write $r=y-Xw$ and use penalty $\lambda_1\|w\|_1+\lambda_2\|w\|^2/2$ with $\lambda_2>0$ and half-sum loss. Stationarity gives $x_j^\top r=\lambda_1\operatorname{sign}(w_j)+\lambda_2 w_j$ for active column $x_j$. Subtract the equations for columns $j,k$ with the same sign.

$$
|w_j-w_k|=\frac{|(x_j-x_k)^\top r|}{\lambda_2}\le\frac{\|x_j-x_k\|\|r\|}{\lambda_2}.\tag{6}
$$

The absolute-value derivatives cancel. Identical columns therefore share weight equally. Without a quadratic penalty this bound disappears.

</details>

[Full lecture and related problem](../lectures/04_elastic_net.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| alpha | Overall strength | Noisy coefficients | Weak signal lost |
| l1_ratio | Fraction on L1 | Little sparsity | Less sharing across columns |

**Strengths (Pros):**

- Can zero weak slopes
- Stabilizes correlated groups

**Weaknesses (Cons):**

- Two tuning dimensions
- Still needs engineered nonlinear terms

**Time & Space Complexity:** $T$ sweeps cost $O(Tnd)$ time with $O(n+d)$ extra space using cached residuals. Dense scoring takes $O(d)$ time and model storage.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Compare fold MAE and the slopes of correlated pairs across mixing fractions at several penalty strengths.

**Before the experiment.** Why did all three mixing fractions give the same answer in the worked example? Try a weak and a strong signal too.

**Practice:** [Open the Colab notebook](../notebooks/04_elastic_net.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Changing the mixing fraction changes both penalties. Retune alpha for each fraction.
- **Related Topics:** [Ridge Regression (L2)](02_ridge_regression.md) · [Lasso Regression (L1)](03_lasso_regression.md) · [Linear Regression](01_linear_regression.md)

#### Problems

1. What happens at the two endpoints of the mixing fraction?
2. Bound the difference of two nonzero, same-sign elastic net coefficients using the residual norm and the distance between their feature columns.
3. Solve the active equations for two close columns. Check positivity, stationarity and the bound.

<details>
<summary>Check your reasoning</summary>

At $\rho=1$ this is lasso. At $\rho=0$ this is ridge with loss averaged over rows. In the sum-of-squares convention of lesson 02 the corresponding ridge penalty is $n\lambda$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/04_elastic_net.ipynb)

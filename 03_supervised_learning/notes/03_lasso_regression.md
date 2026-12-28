# 03.1c · Lasso Regression (L1)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/03_lasso_regression.md) · [Worked matrix example](../lectures/03_lasso_regression.md#worked-matrix-example) · [Colab notebook](../notebooks/03_lasso_regression.ipynb)

### 1. The Big Picture (What & Why)

**What can make an irrelevant coefficient exactly zero?**

- **What is it?** Lasso fits a line and can set some slopes exactly to zero. The remaining features make up its prediction rule.
- **Why do we use it?** Ridge typically keeps every predictor. Lasso can simplify a model by dropping weak columns entirely.
- **Real-World Analogy:** A noise gate mutes quiet signals and passes only the part above its threshold.
- **Best Used For:** Wide tables with few useful signals, such as screening hundreds of sensor readings for equipment wear.

### 2. How It Works (Intuition & Algorithm)

1. Standardize each feature on the training fold.
2. Remove one column's contribution and measure its remaining alignment with the target.
3. Threshold that signal and cycle through columns until stable. Predict with surviving slopes.

### 3. Visual / Diagram

```text
partial signal c -> soft threshold (lambda = 2)
          -5     -> -3
           1     ->  0
           4     ->  2
```

![For a feature with mean square one and penalty 0.5, lasso is flat at zero for alignments between −0.5 and 0.5. Ridge crosses zero at just one point.](../diagrams/03_lasso_regression.svg)

*Inside the shaded interval, moving the coefficient away from zero costs at least as much as it saves in fitting error.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. There are $d$ slopes. Index $i$ selects an observation and $j$ selects one predictor.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ X_{:j}$ | $n\times d,\ n\times1$ | Features of $n$ rows and the entire $j$th feature column. We write $x_i$ for one input and $X_{:j}$ for a column. |
| $y,\ w,\ b$ | $n\times1,\ d\times1,\ 1$ | Targets, slopes and unpenalized offset. Center training data when fitting the offset. |
| $r_j$ | $n\times1$ | Partial residual after subtracting predictions from every column except $j$. |
| $a,\ c$ | $1$ | Mean square of column $j$ and its dot product with the partial residual divided by $n$. |
| $\lambda,\ S_\lambda$ | $1,\ \mathbb R\to\mathbb R$ | Penalty and soft threshold. $\Vert w\Vert _1=\sum_j\lvert w_j\rvert$ charges for absolute slope size. |

**Model / Hypothesis Equation (Normal Form):** $\hat y_i=b+x_i^\top w$, where $w$ contains slopes and $b$ is an unpenalized intercept.

For centered data or a fixed zero intercept, $r_j=y-Xw+X_{:j}w_j$. Define $S_\lambda(c)=\operatorname{sign}(c)\max(|c|-\lambda,0)$.

**Loss / Objective Function:** $J$ adds $\lambda$ times the sum of absolute slopes to half the mean squared error. The corner at zero allows exact zeros.

**How the equations follow**

Hold every other slope fixed and try $t$ for slope $j$. Expanding $\|r_j-X_{:j}t\|^2/(2n)$ leaves the following terms that depend on $t$.

$$
J_j(t)=\tfrac12at^2-ct+\lambda|t|,\quad a=X_{:j}^\top X_{:j}/n,\quad c=X_{:j}^\top r_j/n.\tag{1}
$$

For $t>0$ the derivative is $at-c+\lambda$. For $t<0$ it is $at-c-\lambda$. When $|c|\le\lambda$, the left derivative at zero is nonpositive and the right one nonnegative. Zero is then the minimum. Otherwise move $c$ toward zero by $\lambda$ and divide by $a$.

**Matrix form**

$$
J=\tfrac1{2n}\|y-Xw\|_2^2+\lambda\|w\|_1\tag{2}
$$

$$
w_j\leftarrow\frac{S_\lambda(X_{:j}^\top r_j/n)}{X_{:j}^\top X_{:j}/n}\tag{3}
$$

**Optimization / Update Rule:** Apply the coordinate update above to each column with positive mean square. Here $\lambda$ is the penalty strength (alpha in the notebook). A signal within $[-\lambda,\lambda]$ gets zero weight.

**Worked example**

$$
X=\begin{bmatrix}-1&1\\1&1\end{bmatrix},\quad y=\begin{bmatrix}-1.75\\2.25\end{bmatrix},\quad X^\top X/2=I_2\tag{4}
$$

$$
X^\top y/2=\begin{bmatrix}2\\0.25\end{bmatrix}\quad\Longrightarrow\quad S_{0.5}(X^\top y/2)=\begin{bmatrix}1.5\\0\end{bmatrix}\tag{5}
$$

Here the intercept is fixed at zero and the columns are orthogonal. Thresholding once solves the problem. With correlated columns each update changes other residuals, so cycle over coordinates until convergence.

**Trace one matrix entry**

![A residual test for sparsity. Xᵀ (2 by 2) times Residual r (2 by 1) gives Xᵀr (2 by 1). Row 2, column 1 gives 1/2.](../diagrams/matrix/03_lasso_regression.svg)

Divide the highlighted result by n = 2. Its magnitude is below 0.5, so the second coefficient may stay zero.

**Key Assumptions:** A sparse linear approximation is useful. Stable identification requires sufficiently distinct informative columns.

#### Further analysis

**Can two lasso solutions disagree about which feature matters?**

For $X=[x,x]$ with $x^\top x/n=1$, $y=3x$, zero intercept and $\lambda=1$, which pairs of coefficients minimize the objective?

<details>
<summary>Worked argument</summary>

Write $s=w_1+w_2$. Then $Xw=sx$ and the squared error is $(3-s)^2x^\top x$. The triangle inequality gives

$$
J(w)=\frac{x^\top x}{2n}(3-s)^2+|w_1|+|w_2|
\ge \tfrac12(3-s)^2+|s|.\tag{6}
$$

The bound is attainable for every $s$ by choosing $(s,0)$. On the positive half-line its derivative is $s-2$, so the convex bound is minimized at $s=2$. Equality then requires both coefficients to be nonnegative. All solutions are $(t,2-t)$ for $0\le t\le2$. They predict $2x$ even when they select different features.

**Scale check.** Unit mean square gives $x^\top x=n$. If we change the assumption to unit length, $x^\top x=1$, the quadratic term becomes $(3-s)^2/(2n)$ and the best sum becomes $\max(3-n,0)$.

</details>

[Full lecture and related problem](../lectures/03_lasso_regression.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| alpha | Threshold strength | Many noisy slopes | All slopes vanish |
| tol | Stopping tolerance | Extra sweeps | Premature stopping |

**Strengths (Pros):**

- Selects features while fitting
- Compact scoring rule

**Weaknesses (Cons):**

- Shrinks large effects
- Can swap correlated inputs

**Time & Space Complexity:** $T$ dense sweeps cost $O(Tnd)$ time and $O(n+d)$ extra space. Dense prediction and weight storage are $O(d)$.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot validation error and the number of nonzero slopes along an alpha grid. Compare the selected columns across folds.

**Before the experiment.** Take $X_{:j}^\top X_{:j}/n=1$. Which values of the partial alignment $c=X_{:j}^\top r_j/n$ survive a penalty of 0.5?

**Practice:** [Open the Colab notebook](../notebooks/03_lasso_regression.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** A zero coefficient need not imply an irrelevant variable. A close substitute may have absorbed its signal.
- **Related Topics:** [Ridge Regression (L2)](02_ridge_regression.md) · [Elastic Net Regression](04_elastic_net.md) · [Relevance Vector Machines (RVM)](23_rvm.md)

#### Problems

1. Why can we not generally solve lasso by adding a constant to the diagonal?
2. For $X=[x,x]$ with $x^\top x/n=1$, $y=3x$, zero intercept and $\lambda=1$, which pairs of coefficients minimize the objective?
3. Construct three minimizers with different supports. Check fitted values and objectives, then try one pair with opposite signs.

<details>
<summary>Check your reasoning</summary>

The L1 penalty has a corner at zero. Its slope depends on the sign of each coefficient and is set-valued there. A diagonal addition corresponds to a quadratic penalty.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/03_lasso_regression.ipynb)

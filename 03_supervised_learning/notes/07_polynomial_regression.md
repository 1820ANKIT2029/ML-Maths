# 03.1g · Polynomial Regression

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/07_polynomial_regression.md) · [Worked matrix example](../lectures/07_polynomial_regression.md#worked-matrix-example) · [Colab notebook](../notebooks/07_polynomial_regression.ipynb)

### 1. The Big Picture (What & Why)

**How can a linear solver learn a bend in a response curve?**

- **What is it?** Polynomial regression fits a curve by treating powers and products of the inputs as extra features. Each feature still gets one linear weight.
- **Why do we use it?** A fixed slope cannot follow a U-shaped response. Powers allow the slope to change with the input.
- **Real-World Analogy:** A braking-distance chart bends upward as speed rises.
- **Best Used For:** Low-dimensional regression with smooth curvature or interactions, such as yield versus temperature.

### 2. How It Works (Intuition & Algorithm)

1. Pick a degree and construct powers and products.
2. Solve for their coefficients by least squares.
3. Apply the identical expansion to every new row before scoring.

### 3. Visual / Diagram

```text
x = 2 -> [1, x, x^2] = [1, 2, 4]
                       dot [1, 1, -0.5] -> 1
```

![Three polynomials pass through the same observations at −1, 0 and 1. At 2 their predictions are 5, 11 and 17.](../diagrams/07_polynomial_regression.svg)

*The cubic term x³ − x vanishes at every measured input. At 2 it contributes 6, so the training rows cannot decide which extension to use.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $x_i,\ y_i$ | $1$ | Input and observed response for example $i$ in a one-feature dataset of $n$ rows. |
| $p,\ j$ | $1$ | Highest power and power index from 0 through $p$. Power zero contributes the constant 1. |
| $\phi(x_i),\ w$ | $(p+1)\times1$ | Vector of powers and their coefficients. $w_0$ is the intercept. |
| $\Phi$ | $n\times(p+1)$ | Expanded design with row $i$ equal to $\phi(x_i)^\top$. |
| $r,\ \lambda$ | $n\times1,\ 1$ | Residuals $y-\Phi w$ and optional strength of the squared slope penalty. |

**Model / Hypothesis Equation (Normal Form):** $\hat y_i=\sum_{j=0}^p w_j x_i^j$ with coefficients $w_0,\ldots,w_p$.

**Loss / Objective Function:** The squared norm sums residual squares over rows. Optionally add $\lambda\sum_{j=1}^p w_j^2$ to discourage large nonconstant coefficients.

**How the equations follow**

At $p=2$, one input becomes $(1,x,x^2)^\top$ and the prediction is $w_0+w_1x+w_2x^2$. The slope with respect to the input is $w_1+2w_2x$, so a fixed coefficient vector can describe a changing rate.

Each coefficient still enters the prediction linearly. For squared error $J$,

$$
\frac{\partial J}{\partial w_j}=-2\sum_{i=1}^n x_i^j r_i,\qquad \nabla_w J=-2\Phi^\top r.\tag{1}
$$

Setting these derivatives to zero balances residuals against each power. The solution is unique when the expanded columns are independent. For one feature, $p+1$ distinct input values suffice.

**Matrix form**

$$
\hat y=\Phi w,\qquad \min_w\|y-\Phi w\|^2\tag{2}
$$

$$
\Phi^\top\Phi w=\Phi^\top y\tag{3}
$$

**Optimization / Update Rule:** Use QR or SVD on the expanded matrix. The notebook’s quick fit lets the regressor add the column of ones.

**Worked example**

$$
\begin{bmatrix}1&-1&1\\1&0&0\\1&1&1\end{bmatrix}\begin{bmatrix}w_0\\w_1\\w_2\end{bmatrix}=\begin{bmatrix}2\\1\\4\end{bmatrix}\quad\Longrightarrow\quad w=\begin{bmatrix}1\\1\\2\end{bmatrix}\tag{4}
$$

$$
\hat y(2)=\begin{bmatrix}1&2&4\end{bmatrix}\begin{bmatrix}1\\1\\2\end{bmatrix}=11\tag{5}
$$

The middle row fixes the intercept. Adding and subtracting the outer equations gives the other coefficients. Because $(-1)^3=-1$, $0^3=0$ and $1^3=1$, a cubic column would duplicate the linear column on these three inputs, so the cubic fit would be nonunique.

**Trace one matrix entry**

![A coefficient change invisible on the training rows. Cubic design (3 by 4) times Direction u (4 by 1) gives Change in fit (3 by 1). Row 1, column 1 gives 0.](../diagrams/matrix/07_polynomial_regression.svg)

The change in coefficients is $u=(0,-1,0,1)^\top$. The cubic and linear terms cancel on all three rows. A new row at x = 2 would give 6 instead of 0.

**Key Assumptions:** The curve should be smooth over the observed range, with enough distinct inputs to identify the terms.

#### Further analysis

**Does changing the origin change the fitted curve?**

Translate a quadratic basis by two units. Prove equality of unpenalized fitted values and explain why a ridge penalty can break the equivalence.

<details>
<summary>Worked argument</summary>

Write $z=x-c$ for a chosen origin $c$. A binomial expansion gives

$$
[1,z,z^2]=[1,x,x^2]\begin{bmatrix}1&-c&c^2\\0&1&-2c\\0&0&1\end{bmatrix}.\tag{6}
$$

The triangular matrix has determinant one, so both designs span the same prediction space. The least-squares projection is identical. The transformation generally changes coefficient lengths, so equal quadratic penalties in the two coordinate systems need not favor the same curve.

</details>

[Full lecture and related problem](../lectures/07_polynomial_regression.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| degree | Highest power | Misses bends | Waves between observations |
| Interaction order | Allowed products | Misses joint effects | Column count explodes |

**Strengths (Pros):**

- Fits curves with a linear solver
- Explicit interaction terms

**Weaknesses (Cons):**

- Unstable extrapolation
- High powers amplify noise

**Time & Space Complexity:** With $m=\binom{d+p}{p}$ total columns from $d$ inputs, dense QR for $n\ge m$ costs $O(nm^2)$ time and $O(nm)$ space. Reusing lower powers gives $O(m)$ scoring time and space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator. Expand powers inside the pipeline and allow only one intercept.

**Sanity Check:** Plot predictions and validation points on a sorted grid. Check for oscillations near both ends.

**Before the experiment.** Draw three curves that agree on every measured input. How far apart are they at 2?

**Practice:** [Open the Colab notebook](../notebooks/07_polynomial_regression.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** A quadratic in the input remains linear in its coefficients. Duplicating the constant column creates redundancy.
- **Related Topics:** [Linear Regression](01_linear_regression.md) · [Ridge Regression (L2)](02_ridge_regression.md) · [Radial Basis Function Networks (RBF)](42_rbf_network.md)

#### Problems

1. Why does the extra cubic term change extrapolation without changing the training fit?
2. Translate a quadratic basis by two units. Prove equality of unpenalized fitted values and explain why a ridge penalty can break the equivalence.
3. Build both design matrices. Recover the basis transformation and compare the two fits on four points.

<details>
<summary>Check your reasoning</summary>

At $x=-1,0,1$, the value of $x^3-x$ is zero. At $x=2$ it is 6. The observations place no restriction on the coefficient of this extra term.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/07_polynomial_regression.ipynb)

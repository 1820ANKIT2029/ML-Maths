# 03.1j · IRLS (Iteratively Reweighted Least Squares)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/10_irls.md) · [Worked matrix example](../lectures/10_irls.md#worked-matrix-example) · [Colab notebook](../notebooks/10_irls.ipynb)

### 1. The Big Picture (What & Why)

**Why can repeated weighted straight-line fits train a logistic classifier?**

- **What is it?** IRLS fits a model by solving a sequence of weighted line-fitting problems. After each fit, it recalculates the targets and how much each row should count.
- **Why do we use it?** A fixed gradient step ignores local curvature. Iterative weighting lets a linear solver account for it.
- **Real-World Analogy:** Refit a local quadratic approximation each time you move down a curved hillside.
- **Best Used For:** Smooth likelihoods on moderate-width tables, such as estimating binary conversion probabilities.

### 2. How It Works (Intuition & Algorithm)

1. Start at zero coefficients and compute current probabilities.
2. Build one working target and curvature weight per row.
3. Solve for the coefficient change, damp if needed and repeat. Apply the sigmoid to new scores.

### 3. Visual / Diagram

```text
w -> p -> weights W and targets z -> weighted solve
^                                           |
+----------- repeat until stable <----------+
```

![Starting from zero log odds, three labels 1, 1, 0 give probabilities of 0.5, curvature weights of 0.25 and working targets 2, 2, −2. The next intercept is 2/3.](../diagrams/10_irls.svg)

*The equal weights make this update an ordinary average of the working targets. The next pass recomputes probabilities and weights at the new intercept.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. There are $n$ observations and $d$ columns including the intercept. The intercept-only example has $d=1$.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ w$ | $n\times d,\ d\times1$ | Design with rows $x_i^\top$ and the current logistic coefficients. |
| $y,\ \eta,\ p$ | $n\times1$ | Binary labels, scores $Xw$ and probabilities $p_i=1/(1+e^{-\eta_i})$. |
| $W,\ z$ | $n\times n,\ n\times1$ | Curvature weights $W_{ii}=p_i(1-p_i)$ with zeros off the diagonal, and working targets on the score scale. |
| $g,\ H,\ \Delta$ | $d\times1,\ d\times d,\ d\times1$ | Gradient, Hessian and change to the coefficients. |
| $C$ | $1$ | Inverse strength of an optional penalty on slopes. The displayed system omits that penalty. |

**Model / Hypothesis Equation (Normal Form):** For logistic IRLS, $P(y_i=1\mid x_i)=1/(1+e^{-x_i^\top w})$. IRLS is the fitting algorithm.

**Loss / Objective Function:** For binary labels minimize $-\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$. Each local step minimizes $\|W^{1/2}(z-Xv)\|^2/2$ over trial coefficients $v$.

**How the equations follow**

The logistic loss has gradient $g=X^\top(p-y)$ and Hessian $H=X^\top WX$. The weight is largest at $p_i=0.5$ and approaches zero at either extreme. For a small coefficient change $\Delta$, use the quadratic approximation to the loss change and its stationarity condition

$$
g^\top\Delta+\tfrac12\Delta^\top H\Delta,\qquad H\Delta=-g.\tag{1}
$$

The second equation sets the derivative of the first expression to zero. Substitute $\Delta=w_{\rm new}-w$ and move the old fit to the right. This gives $Hw_{\rm new}=X^\top(WXw+y-p)$. Factoring $W$ out of the parentheses gives the working target $z$. Recompute it after every step.

**Matrix form**

$$
z=\eta+W^{-1}(y-p),\quad (X^\top WX)w_{\rm new}=X^\top Wz\tag{2}
$$

$$
(X^\top WX)\Delta=X^\top(y-p),\qquad w_{\rm new}=w+\Delta\tag{3}
$$

**Optimization / Update Rule:** Solve for $\Delta$ above. For the quick fit's L2 penalty $\|w_{\rm slopes}\|^2/(2C)$ add $1/C$ to slope diagonals and subtract $w_{\rm slopes}/C$ on the right. Newton-Cholesky uses this curvature.

**Worked example**

$$
X=\begin{bmatrix}1\\1\\1\end{bmatrix},\quad y=\begin{bmatrix}1\\1\\0\end{bmatrix},\quad w=0,\quad W=\tfrac14 I_3\tag{4}
$$

$$
z=\begin{bmatrix}2\\2\\-2\end{bmatrix},\quad \tfrac34 w_{\rm new}=\tfrac12\quad\Rightarrow\quad w_{\rm new}=2/3\tag{5}
$$

All three probabilities start at 0.5. The first update is the weighted mean of the working responses. Recompute $W$ and $z$ at the new score. The exact intercept here is $\log 2$.

**Trace one matrix entry**

![Check the intercept update before dividing. XᵀW (1 by 3) times Working target z (3 by 1) gives Right side (1 by 1). Row 1, column 1 gives 1/2.](../diagrams/matrix/10_irls.svg)

The other side is 3/4 times the new intercept. Dividing 1/2 by 3/4 gives 2/3.

**Key Assumptions:** Finite probabilities and sufficient weighted rank or regularization. Near-separation can make weights tiny.

#### Further analysis

**Can a Newton step make the fit worse?**

For two opposite binary labels and only an intercept, start at a logit of 5. Show why a full IRLS step overshoots and find a shorter step that lowers the loss.

<details>
<summary>Worked argument</summary>

With opposite labels the optimum probability is one half. For logit $b$ let $p=\sigma(b)$. The negative log likelihood has gradient $2p-1$ and curvature $2p(1-p)$, giving

$$
\Delta=-\frac{2p-1}{2p(1-p)}=-\sinh b.\tag{6}
$$

At $b=5$ the direction is about $-74.2$. The local quadratic approximation is unreliable across that distance. Since the loss is symmetric and increases with $|b|$, any step fraction $a$ satisfying $0<a<10/\sinh(5)$ improves it. Repeated halving first succeeds at $1/8$.

</details>

[Full lecture and related problem](../lectures/10_irls.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| C | Inverse penalty | Excess shrinkage | Ill-conditioned solves |
| tol | Convergence tolerance | Many iterations | Early termination |

**Strengths (Pros):**

- Uses curvature
- Often few iterations near optimum

**Weaknesses (Cons):**

- Expensive for wide data
- Tiny weights cause numerical issues

**Time & Space Complexity:** Each step takes $O(nd^2+d^3)$ time and $O(nd+d^2)$ space with row weighting. Prediction uses $O(d)$ time and weight storage.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Track penalized loss over accepted steps and compare test probabilities with an L-BFGS fit at the same C.

**Before the experiment.** Do the weighted least squares and Newton updates really agree away from the starting point?

**Practice:** [Open the Colab notebook](../notebooks/10_irls.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Discarding low-weight rows can remove confidently wrong cases. Their score residuals may be large.
- **Related Topics:** [Logistic Regression](05_logistic_regression.md) · [Generalized Linear Models (GLM)](09_generalized_linear_models.md) · [Linear Regression](01_linear_regression.md)

#### Problems

1. Why use the equation for the increment in code?
2. For two opposite binary labels and only an intercept, start at a logit of 5. Show why a full IRLS step overshoots and find a shorter step that lowers the loss.
3. Compute the Newton direction. Halve the step repeatedly until the stable binary loss falls below its starting value.

<details>
<summary>Check your reasoning</summary>

It avoids explicitly dividing by nearly zero logistic weights. The remaining curvature matrix may still need damping or a penalty if it is nearly singular.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/10_irls.ipynb)

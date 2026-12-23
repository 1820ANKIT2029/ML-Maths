# 03.4d · Kernel Ridge Regression

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/22_kernel_ridge.md) · [Worked matrix example](../lectures/22_kernel_ridge.md#worked-matrix-example) · [Colab notebook](../notebooks/22_kernel_ridge.ipynb)

### 1. The Big Picture (What & Why)

**How does ridge regression work with infinitely many implicit features?**

- **What is it?** Kernel ridge regression predicts a number by combining similarities to training examples. A penalty keeps the fitted curve from following every fluctuation.
- **Why do we use it?** Explicit polynomial expansions grow rapidly. Kernel ridge can fit a much richer basis using one coefficient per example.
- **Real-World Analogy:** Each observed location contributes a weighted ripple to a smooth surface.
- **Best Used For:** Nonlinear numeric regression where the full pairwise matrix fits in memory, such as calibration curves.

### 2. How It Works (Intuition & Algorithm)

1. Compute pairwise training similarities.
2. Add a diagonal penalty and solve for dual weights.
3. Multiply new-to-training similarities by those weights.

### 3. Visual / Diagram

```text
training X -> Gram K -> solve (K + lambda I) alpha = y
query x    -> similarities k(x,X) -> dot alpha -> value
```

![When two training inputs have similarity 0.5, the shared target direction has eigenvalue 1.5 and retains more signal than the opposing direction with eigenvalue 0.5.](../diagrams/22_kernel_ridge.svg)

*At a penalty of 0.5, equal targets retain 75% of their magnitude. Opposite targets retain 50%.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $\Phi,\ w$ | $n\times m,\ m\times1$ | $n$ observations in an $m$-feature representation and their primal regression weights. |
| $K,\ K_*$ | $n\times n,\ q\times n$ | Training Gram matrix $K=\Phi\Phi^\top$ and the kernel values from $q$ queries to training rows. |
| $y,\ \alpha$ | $n\times1$ | Targets and learned weights on the training examples. |
| $\lambda,\ I_n$ | $1,\ n\times n$ | Positive penalty strength and identity matrix. The diagonal shift adds $\lambda$ to every eigenvalue. |
| $\hat y_*$ | $q\times1$ | Predictions for the query inputs. The kernel $k(x,z)$ is the feature-space inner product. |

**Model / Hypothesis Equation (Normal Form):** $\hat f(x)=\sum_{i=1}^n\alpha_i k(x,x_i)$, where $\alpha$ are dual coefficients.

The notebook’s quick fit uses $k(x,z)=\exp(-\gamma\|x-z\|^2)$, with $\gamma$ setting how quickly similarity decays.

**Loss / Objective Function:** Squared residuals plus $\lambda$ times the squared feature-space weight norm discourage complex fits. KernelRidge calls the penalty alpha, distinct from the dual vector.

**How the equations follow**

Differentiate the penalized least-squares objective to obtain $(\Phi^\top\Phi+\lambda I_m)w=\Phi^\top y$. Rearranging shows $w$ lies in the span of the training feature vectors.

$$
w=\Phi^\top\frac{y-\Phi w}{\lambda}=\Phi^\top\alpha,\qquad \lambda\alpha=y-K\alpha.\tag{1}
$$

Moving $K\alpha$ to the left gives an $n$-variable system. Query predictions only require $K_*$, even when the underlying feature map is too large to construct. The fitted training responses are $K(K+\lambda I_n)^{-1}y$.

**Matrix form**

$$
\min_w\|y-\Phi w\|^2+\lambda\|w\|^2,\qquad w=\Phi^\top\alpha\tag{2}
$$

$$
(K+\lambda I_n)\alpha=y,\qquad \hat y_*=K_*\alpha\tag{3}
$$

The identity $(\Phi^\top\Phi+\lambda I_m)\Phi^\top=\Phi^\top(K+\lambda I_n)$ turns the feature-space equations into a solve with one unknown per training example.

**Optimization / Update Rule:** Solve the displayed shifted system via Cholesky for $\lambda>0$. In an eigendirection of $K$ with eigenvalue $s$, fitted training values retain fraction $s/(s+\lambda)$ of the target.

**Worked example**

$$
\begin{bmatrix}1.5&0.5\\0.5&1.5\end{bmatrix}\alpha=\begin{bmatrix}1\\-1\end{bmatrix}\quad\Longrightarrow\quad\alpha=\begin{bmatrix}1\\-1\end{bmatrix}\tag{4}
$$

$$
\hat y_*=\begin{bmatrix}0.8&0.3\end{bmatrix}\begin{bmatrix}1\\-1\end{bmatrix}=0.5\tag{5}
$$

Here $K$ has unit diagonal and off-diagonal 0.5, with $\lambda=0.5$. The target points in a direction of eigenvalue 0.5. Multiplying back by $K$ gives training predictions $(0.5,-0.5)^\top$.

**Trace one matrix entry**

![Separate a shared signal from a contrast. Smoothing matrix (2 by 2) times Two targets (2 by 2) gives Fitted columns (2 by 2). Row 1, column 2 gives 1/2.](../diagrams/matrix/22_kernel_ridge.svg)

The left matrix is $K(K+\lambda I)^{-1}$. Column one keeps three quarters of a shared signal. Column two keeps one half of a contrast.

**Key Assumptions:** The kernel is positive semidefinite and nearby inputs in its geometry have related responses.

#### Further analysis

**Can we leave out a point without solving the whole system again?**

Derive the leave-one-out residual from a single regularized Gram matrix. Assume a fixed kernel and a fixed positive diagonal penalty.

<details>
<summary>Worked argument</summary>

Move the omitted point first and write $K+\lambda I$ in blocks with scalar $a$, cross-column $b$ and remaining block $D$. Let $\alpha=(K+\lambda I)^{-1}y$. Eliminating the remaining coefficients gives

$$
(a-b^\top D^{-1}b)\alpha_1=y_1-b^\top D^{-1}y_{-1}.\tag{6}
$$

The right side is the deleted residual. Solving the same system with the first unit vector as response shows that the first inverse diagonal entry is $1/(a-b^\top D^{-1}b)$. Thus for any row $i$ the deleted residual equals $\alpha_i/[(K+\lambda I)^{-1}]_{ii}$. Relearning preprocessing within a fold can change the Gram matrix and invalidate the shortcut.

</details>

[Full lecture and related problem](../lectures/22_kernel_ridge.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| alpha | Ridge strength | Interpolates noise | Shrinks toward zero |
| gamma | RBF locality | Loses detail | Poor interpolation in gaps |

**Strengths (Pros):**

- Closed linear solve
- Implicit nonlinear features

**Weaknesses (Cons):**

- Dense prediction
- No native uncertainty bands

**Time & Space Complexity:** With $d$ features, dense training takes $O(n^2d+n^3)$ time and $O(n^2+nd)$ space. RBF scoring takes $O(nd)$ time and model storage.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot held-out MAE over a grid of both penalties and kernel widths. Inspect predictions in gaps.

**Before the experiment.** For two similar inputs, which is easier to retain, equal targets or opposite targets?

**Practice:** [Open the Colab notebook](../notebooks/22_kernel_ridge.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** An uncentered RBF fit with no intercept tends toward zero far from the data. Check whether that baseline makes sense.
- **Related Topics:** [Ridge Regression (L2)](02_ridge_regression.md) · [Gaussian Processes](15_gaussian_processes.md) · [Support Vector Regression (SVR)](20_svr.md)

#### Problems

1. What happens to a target direction with eigenvalue zero?
2. Derive the leave-one-out residual from a single regularized Gram matrix. Assume a fixed kernel and a fixed positive diagonal penalty.
3. Compute all deleted residuals with a single system solve. Check each one against an explicit fit on the remaining rows.

<details>
<summary>Check your reasoning</summary>

Its fitted component is zero. The shrinkage factor is $s/(s+\lambda)$ for eigenvalue $s$. Solving for $\alpha$ is still well-defined because $\lambda>0$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/22_kernel_ridge.ipynb)

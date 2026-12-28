# 03.4b · Support Vector Regression (SVR)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/20_svr.md) · [Worked matrix example](../lectures/20_svr.md#worked-matrix-example) · [Colab notebook](../notebooks/20_svr.ipynb)

### 1. The Big Picture (What & Why)

**What if an error smaller than a measurement tolerance costs nothing?**

- **What is it?** Support vector regression fits a curve with a tolerance band around it. Only the part of each error outside that band counts toward the fitting loss.
- **Why do we use it?** Squared error reacts to every tiny deviation. A tolerance tube can ignore differences smaller than measurement precision.
- **Real-World Analogy:** A quality inspector charges only for the part of a deviation beyond tolerance.
- **Best Used For:** Small or medium regression problems with noisy measurements and a meaningful error tolerance.

### 2. How It Works (Intuition & Algorithm)

1. Map inputs to features and draw a tube around a candidate function.
2. Penalize excess deviations and function complexity.
3. Solve the constrained problem and combine support-vector contributions for new inputs.

### 3. Visual / Diagram

```text
                                      * outside: pay excess
upper edge     f(x) + epsilon ----------------------------
                                      * inside: zero loss
prediction     f(x)           ----------------------------
lower edge     f(x) - epsilon ----------------------------
```

![At three inputs the predictions are 1.1, 1.5 and 3. The first observation lies inside the tolerance band, the second on its edge and the third 0.5 above the band.](../diagrams/20_svr.svg)

*The three absolute errors are 0.1, 0.5 and 1.0. With a tolerance of 0.5, the corresponding losses are 0, 0 and 0.5.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. There are $n$ training observations. A signed residual is positive when the prediction falls below the observed value.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $\Phi,\ w$ | $n\times m,\ m\times1$ | Transformed feature rows $\phi(x_i)^\top$ and slopes for $m$ features. The original inputs have width $d$. |
| $b,\ y,\ r$ | $1,\ n\times1,\ n\times1$ | Offset, observed responses and residuals $r_i=y_i-f(x_i)$. |
| $\epsilon,\ C$ | $1$ | Allowed deviation in response units and penalty per unit of excess deviation. |
| $L_\epsilon,\ s$ | $n\times1$ | Per-row losses and signed directions of violations. $[u]_+=\max(u,0)$ and $\mathbf1_n$ is the ones vector. |
| $\alpha_i,\ \alpha_i^*$ | $1$ | Nonnegative multipliers for errors above and below the tube. $k(x,z)$ measures feature similarity. |

**Model / Hypothesis Equation (Normal Form):** $f(x)=w^\top\phi(x)+b$ where $\phi$ maps $d$ input features into the fitted space and $b$ is a free offset.

**Loss / Objective Function:** The tube half-width $\epsilon$ uses target units. $C$ multiplies the sum of distances beyond the tube. The squared norm controls function size.

**How the equations follow**

An underprediction beyond the tolerance requires slack $\xi_i=[r_i-\epsilon]_+$. An overprediction needs $\xi_i^*=[-r_i-\epsilon]_+$. At most one is positive.

$$
\xi_i+\xi_i^*=\max(0,|r_i|-\epsilon).\tag{1}
$$

Inside the band the loss is flat. Outside, increasing a low prediction reduces the loss at unit rate. This gives the signed update below, choosing zero contribution exactly on the edge. The regularizer still acts even if every prediction is inside the tube.

**Matrix form**

$$
r=y-\Phi w-b\mathbf1_n,\qquad L_\epsilon=[|r|-\epsilon\mathbf1_n]_+\tag{2}
$$

$$
\min_{w,b}\ \tfrac12 w^\top w+C\mathbf1_n^\top L_\epsilon\tag{3}
$$

**Optimization / Update Rule:** Let $s_i=\operatorname{sign}(r_i)\mathbf1[|r_i|>\epsilon]$. A primal step of size $\eta$ is $w\leftarrow w-\eta(w-C\Phi^\top s)$ and $b\leftarrow b+\eta C\sum_i s_i$. The notebook’s quick fit solves the kernel dual with a Gaussian kernel $k(x,z)=\exp(-\gamma\|x-z\|^2)$.

**Worked example**

$$
y=\begin{bmatrix}1\\2\\4\end{bmatrix},\quad \hat y=\begin{bmatrix}1.1\\1.5\\3\end{bmatrix},\quad r=\begin{bmatrix}-0.1\\0.5\\1\end{bmatrix}\tag{4}
$$

$$
L_{0.5}=\begin{bmatrix}0\\0\\0.5\end{bmatrix},\qquad \mathbf1_3^\top L_{0.5}=0.5\tag{5}
$$

The second residual sits exactly on the tube and contributes zero. Only the last row contributes to the loss sum. In a kernel fit the learned function can be written $f(x)=\sum_i(\alpha_i-\alpha_i^*)k(x_i,x)+b$.

**Trace one matrix entry**

![Sum only the excess errors. Ones row (1 by 3) times Tube losses (3 by 1) gives Total loss (1 by 1). Row 1, column 1 gives 1/2.](../diagrams/matrix/20_svr.svg)

The second residual lies on the boundary. It contributes zero to this sum even though a boundary point can be a support vector.

**Key Assumptions:** A smooth function in the chosen feature space and comparable noise tolerances across inputs.

#### Further analysis

**When does an entire interval of predictions minimize the tube loss?**

Fit a constant to responses 1 and 5 with an unpenalized intercept. Find all optimal constants for tube widths one and three.

<details>
<summary>Worked argument</summary>

For a constant $b$ each loss is the distance from $b$ to an interval $I_i=[y_i-\epsilon,y_i+\epsilon]$. For disjoint intervals, let $u_i$ be a closest point in $I_i$ to $b$. The triangle inequality gives $|b-u_1|+|b-u_2|\ge |u_1-u_2|\ge 4-2\epsilon$. Equality holds exactly on the closed gap between the two intervals. If they overlap, both losses vanish exactly on the intersection. Thus the minimum summed distance is

$$
\min_b\sum_{i=1}^2\operatorname{dist}(b,I_i)=\max(0,4-2\epsilon).\tag{6}
$$

For width one the intervals touch the gap at 2 and 4. Any point between them has loss two. For width three they overlap on $[2,4]$, giving zero loss there. The same minimizers can have different training losses.

</details>

[Full lecture and related problem](../lectures/20_svr.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| epsilon | Tube half-width | Many support vectors | Ignores useful differences |
| C | Excess penalty | Too flat | Chases unusual values |
| gamma | Inverse RBF range squared | Too smooth | Highly localized fit |

**Strengths (Pros):**

- Ignores small noise
- Can learn nonlinear curves

**Weaknesses (Cons):**

- Expensive large fits
- Sensitive to target units

**Time & Space Complexity:** A full kernel matrix costs $O(n^2d)$ time and $O(n^2)$ storage before solver iterations. With $s$ support vectors, RBF prediction takes $O(sd)$ time and model space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot held-out residuals with lines at both tube edges. Track the fraction inside alongside MAE and support count.

**Before the experiment.** Compare the penalty for a measurement error near zero and for a very large error.

**Practice:** [Open the Colab notebook](../notebooks/20_svr.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** The tolerance is a training choice. It is not a prediction interval with guaranteed coverage.
- **Related Topics:** [Support Vector Machines (SVM)](19_svm.md) · [Kernel Ridge Regression](22_kernel_ridge.md) · [Gaussian Processes](15_gaussian_processes.md)

#### Problems

1. If every residual lies inside the tube, must the whole objective be zero?
2. Fit a constant to responses 1 and 5 with an unpenalized intercept. Find all optimal constants for tube widths one and three.
3. Evaluate summed epsilon-insensitive loss on a grid. Compare the optimal endpoints and the minimum for each width.

<details>
<summary>Check your reasoning</summary>

Only the loss term must vanish. Nonzero feature weights still contribute $\|w\|^2/2$. The tube width is measured in units of the target.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/20_svr.ipynb)

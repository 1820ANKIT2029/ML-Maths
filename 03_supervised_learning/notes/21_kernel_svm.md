# 03.4c · Kernel SVM (RBF, Polynomial, Sigmoid)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/21_kernel_svm.md) · [Worked matrix example](../lectures/21_kernel_svm.md#worked-matrix-example) · [Colab notebook](../notebooks/21_kernel_svm.ipynb)

### 1. The Big Picture (What & Why)

**How can an inner-product method separate curved clusters?**

- **What is it?** A kernel SVM compares a new case with influential training examples. The comparison rule lets the model draw curved boundaries in the original input space.
- **Why do we use it?** A line cannot separate interlocking curves. Pairwise similarities can give a linear separator in a richer feature space.
- **Real-World Analogy:** Compare a new shape with a few influential templates and combine their signed votes.
- **Best Used For:** Small and medium nonlinear classification datasets, such as curved clusters of sensor readings.

### 2. How It Works (Intuition & Algorithm)

1. Scale coordinates and choose a similarity function.
2. Evaluate training pairs and solve for constrained multipliers.
3. Compare a new point with support vectors and threshold the signed sum.

### 3. Visual / Diagram

```text
query x -> similarities to support vectors [k1,k2,k3]
        -> signed weights [+, -, +] -> sum + bias -> sign
```

![An inner cluster is surrounded by an outer ring in two dimensions. Plotting squared distance from the center puts the groups on opposite sides of a threshold.](../diagrams/21_kernel_svm.svg)

*The feature x₁² + x₂² makes a circular boundary possible with a single threshold. A kernel can supply a feature space without explicitly listing its coordinates.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Each input has $d$ features. The star on $K_*$ and $f_*$ marks queries made after training.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $x_i,\ y_i$ | $d\times1,\ 1$ | Training input and its label, either $-1$ or $1$. The feature map $\phi$ can be implicit. |
| $K,\ D,\ Q$ | $n\times n$ | Similarities $K_{ij}=k(x_i,x_j)$, diagonal labels $D=\operatorname{diag}(y)$ and signed similarities $Q=DKD$. |
| $\alpha,\ C$ | $n\times1,\ 1$ | Nonnegative training multipliers and their upper bound, which sets the cost of margin violations. |
| $K_*,\ f_*$ | $q\times n,\ q\times1$ | Similarities between $q$ queries and $n$ training rows, then scores with bias $b$ added. |
| $\mathbf1_n,\ \mathbf1_q$ | $n\times1,\ q\times1$ | Ones vectors for summing coefficients or repeating the intercept. |

**Model / Hypothesis Equation (Normal Form):** $f(x)=b+\sum_i\alpha_i y_i k(x_i,x)$. Use $e^{-\gamma\|x-z\|^2}$ for RBF, $(\gamma x^\top z+r)^p$ for polynomial degree $p$, or $\tanh(\gamma x^\top z+r)$ for a sigmoid kernel. Here $z$ is the comparison input, $\gamma$ scales the input and $r$ is an offset.

**Loss / Objective Function:** The displayed dual maximizes a linear reward minus a quadratic interaction cost. $C$ bounds multipliers and trades margin against hinge violations. Labels are $-1,+1$.

**How the equations follow**

In the feature space the fitted normal vector is $w=\sum_i\alpha_i y_i\phi(x_i)$. The kernel gives the inner product $k(x_i,x_j)=\phi(x_i)^\top\phi(x_j)$. Expanding the squared norm produces the quadratic cost.

$$
\|w\|^2=\sum_{i,j}\alpha_i\alpha_j y_i y_j K_{ij}=\alpha^\top Q\alpha.\tag{1}
$$

The free intercept gives the balance constraint $y^\top\alpha=0$. At a query, each row with nonzero $\alpha_i$ casts a signed vote proportional to its similarity. The sign of the sum plus $b$ gives the label.

**Matrix form**

$$
\max_{\alpha}\ \mathbf1_n^\top\alpha-\tfrac12\alpha^\top Q\alpha,\qquad 0\le\alpha_i\le C,\quad y^\top\alpha=0\tag{2}
$$

$$
f_*=K_*D\alpha+b\mathbf1_q,\qquad \hat y_*=\operatorname{sign}(f_*)\tag{3}
$$

Writing $w=\sum_i\alpha_i y_i\phi(x_i)$ eliminates the feature vector from the prediction. Each query needs only its kernel values against training rows, weighted by $y_i\alpha_i$.

**Optimization / Update Rule:** Update multiplier pairs while preserving $y^\top\alpha=0$ and the box constraints. For a free support vector $0<\alpha_i<C$, recover $b=y_i-\sum_j\alpha_j y_j K_{ji}$.

**Worked example**

$$
K=\begin{bmatrix}1&1/16\\1/16&1\end{bmatrix},\quad D=\begin{bmatrix}-1&0\\0&1\end{bmatrix},\quad\alpha=\begin{bmatrix}1\\1\end{bmatrix}\tag{4}
$$

$$
f_*=\begin{bmatrix}1/16&1\\1/2&1/2\end{bmatrix}\begin{bmatrix}-1\\1\end{bmatrix}=\begin{bmatrix}15/16\\0\end{bmatrix}\tag{5}
$$

For training inputs $-1,1$, the RBF kernel with $\gamma=\log 2$ gives $k(x,z)=2^{-(x-z)^2}$. With $C=1$ and $b=0$, the queries $1,0$ receive a positive score and a tie. Only rows with nonzero $\alpha_i$ are needed at prediction.

**Trace one matrix entry**

![Evaluate the signed support-vector expansion. Query similarities (2 by 2) times Dα (2 by 1) gives Query scores (2 by 1). Row 1, column 1 gives 15/16.](../diagrams/matrix/21_kernel_svm.svg)

The first query has high similarity to the positive point. The second has equal similarity to both points and lands exactly on the boundary.

**Key Assumptions:** A positive semidefinite kernel gives a convex training problem. A sigmoid similarity can violate this for some settings.

#### Further analysis

**Is a symmetric similarity table always a valid kernel?**

Derive a necessary condition on every two-point Gram matrix. Decide whether self-similarity one and cross-similarity two can arise from inner products.

<details>
<summary>Worked argument</summary>

If $K_{ij}=\phi(x_i)^\top\phi(x_j)$, then any real coefficient vector $a$ satisfies

$$
a^\top Ka=\left\|\sum_i a_i\phi(x_i)\right\|^2\ge0.\tag{6}
$$

For two points this requires nonnegative diagonals and $K_{12}^2\le K_{11}K_{22}$ by Cauchy–Schwarz. With unit diagonal and cross-similarity two, $a=(1,-1)^\top$ gives $-2$. This would be a negative squared distance. A valid kernel guarantees positive semidefiniteness for every finite sample.

</details>

[Full lecture and related problem](../lectures/21_kernel_svm.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| C | Violation cost | Loose boundary | Fits noisy labels |
| gamma | RBF locality | Nearly constant similarities | Isolated islands |
| degree | Polynomial order | Limited interactions | Unstable large values |

**Strengths (Pros):**

- Nonlinear boundaries
- Only support vectors needed to score

**Weaknesses (Cons):**

- Costly training pairs
- Joint tuning needed

**Time & Space Complexity:** Building a full Gram matrix for $d$ features costs $O(n^2d)$ time and $O(n^2)$ space. Optimization adds solver-dependent iterations. RBF scoring with $s$ support vectors takes $O(sd)$ time and model space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot a two-feature decision boundary for several gamma values. Compare validation accuracy and support fraction.

**Before the experiment.** Keep the support points and weights fixed. How does gamma change the range of influence of each support point?

**Practice:** [Open the Colab notebook](../notebooks/21_kernel_svm.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** An impressive training score at large gamma may simply reflect a separate region around every training point.
- **Related Topics:** [Support Vector Machines (SVM)](19_svm.md) · [Kernel Ridge Regression](22_kernel_ridge.md) · [K-Nearest Neighbors (KNN)](11_knn.md)

#### Problems

1. Why does a positive semidefinite Gram matrix matter?
2. Derive a necessary condition on every two-point Gram matrix. Decide whether self-similarity one and cross-similarity two can arise from inner products.
3. Find a vector with a negative quadratic form. Compare the invalid table against a Gaussian kernel on the same two inputs.

<details>
<summary>Check your reasoning</summary>

For every $v$, $v^\top Qv=(Dv)^\top K(Dv)\ge0$, so the dual is concave. RBF and standard polynomial kernels satisfy this condition. A sigmoid kernel can fail it.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/21_kernel_svm.ipynb)

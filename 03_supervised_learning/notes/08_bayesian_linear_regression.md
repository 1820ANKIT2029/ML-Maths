# 03.1h · Bayesian Linear Regression

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/08_bayesian_linear_regression.md) · [Worked matrix example](../lectures/08_bayesian_linear_regression.md#worked-matrix-example) · [Colab notebook](../notebooks/08_bayesian_linear_regression.ipynb)

### 1. The Big Picture (What & Why)

**How uncertain is the line, and how much more variable is a new observation?**

- **What is it?** Bayesian linear regression keeps track of many plausible lines and how strongly the data support each one. It can report both a prediction and its uncertainty.
- **Why do we use it?** Least squares gives one fitted line. A distribution over lines shows how uncertain the fit remains in sparsely observed directions.
- **Real-World Analogy:** Start with a fan of plausible trend lines and narrow the fan where measurements accumulate.
- **Best Used For:** Small or medium numeric regression tables where prediction intervals guide decisions, such as instrument calibration.

### 2. How It Works (Intuition & Algorithm)

1. Choose prior and noise precisions.
2. Combine their information with observed inputs and targets to obtain the weight posterior.
3. Project that posterior onto a new input and add fresh noise variance.

### 3. Visual / Diagram

```text
prior over slopes + observations -> posterior (m, S)
new x -> mean x'm   |   variance x'Sx + noise variance
```

![Two intervals surround the posterior mean line. At the origin the mean is fixed but the next observation still has a nonzero interval.](../diagrams/08_bayesian_linear_regression.svg)

*The middle line has slope 5/3. Only the outer band includes the unit noise variance of a new observation.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ y,\ w$ | $n\times d,\ n\times1,\ d\times1$ | $n$ inputs, their measured responses and uncertain slopes for $d$ features. |
| $\alpha,\ \beta$ | $1$ | Prior weight precision and observation precision. Precision is reciprocal variance. |
| $m,\ S$ | $d\times1,\ d\times d$ | Posterior mean and covariance of the slopes after seeing the data. $S^{-1}$ is their precision matrix. |
| $X_*,\ y_*$ | $q\times d,\ q\times1$ | $q$ future inputs and their responses. A star identifies a prediction at a new input. |
| $I_d,\ I_n,\ I_q$ | $d\times d,\ n\times n,\ q\times q$ | Identity matrices. $\mathcal N(m,S)$ is a Gaussian with mean $m$ and covariance $S$. |

**Model / Hypothesis Equation (Normal Form):** $y_i=x_i^\top w+\epsilon_i$ with Gaussian noise $\epsilon_i$. Precision means inverse variance. $\alpha$ controls weights and $\beta$ controls noise.

**Loss / Objective Function:** For fixed precisions, the negative log posterior up to a constant is $J=\frac{\beta}{2}\|y-Xw\|^2+\frac{\alpha}{2}\|w\|^2$. Its minimizer is also the posterior mean.

**How the equations follow**

Start with $w\sim\mathcal N(0,\alpha^{-1}I_d)$. Given $w$, the response vector has distribution $\mathcal N(Xw,\beta^{-1}I_n)$. Multiplying the prior by the likelihood adds their negative logarithms.

$$
2J=w^\top(\alpha I_d+\beta X^\top X)w-2w^\top\beta X^\top y+\text{constant}.\tag{1}
$$

Match the quadratic and linear terms with $(w-m)^\top S^{-1}(w-m)$. This gives $S^{-1}$ and $S^{-1}m=\beta X^\top y$. For a new input $x_*$ the uncertain slope contributes variance $x_*^\top Sx_*$. A fresh measurement adds independent variance $1/\beta$.

**Matrix form**

$$
S^{-1}=\alpha I_d+\beta X^\top X,\qquad m=\beta S X^\top y\tag{2}
$$

$$
E[y_*\mid y]=X_*m,\quad \operatorname{Cov}(y_*\mid y)=X_*S X_*^\top+\beta^{-1}I_q\tag{3}
$$

The weight posterior has precision equal to prior precision plus data precision. Multiplying by $X_*$ propagates weight uncertainty to new predictions. Only fresh measurement noise contributes the extra diagonal term.

**Optimization / Update Rule:** Solve $S^{-1}m=\beta X^\top y$. BayesianRidge estimates precisions by evidence updates. The weight and observation noise precisions are distinct parameters.

**Worked example**

$$
X=\begin{bmatrix}1\\2\end{bmatrix},\quad y=\begin{bmatrix}2\\4\end{bmatrix},\quad \alpha=\beta=1\quad\Rightarrow\quad S=1/6,\ m=5/3\tag{4}
$$

$$
X_*=\begin{bmatrix}0\\3\end{bmatrix},\quad X_*m=\begin{bmatrix}0\\5\end{bmatrix},\quad \operatorname{Cov}(y_*\mid y)=\begin{bmatrix}1&0\\0&2.5\end{bmatrix}\tag{5}
$$

The line goes through zero. At input 3 the uncertain slope contributes $9/6=1.5$ variance and new noise contributes 1. At zero only the observation noise remains.

**Trace one matrix entry**

![Shared slope uncertainty creates covariance. New inputs (2 by 1) times Inputs transposed (1 by 2) gives Outer product (2 by 2). Row 1, column 2 gives 3.](../diagrams/matrix/08_bayesian_linear_regression.svg)

This second calculation uses query inputs 1 and 3. Scale the highlighted 3 by the slope variance 1/6. Independent measurement noise changes only the diagonal.

**Key Assumptions:** Independent Gaussian errors with common variance and a plausible linear mean. Treat the fitted intercept as fixed in this example.

#### Further analysis

**What does a second reading teach us about uncertainty?**

Update a scalar Gaussian prior with two independent readings of equal known variance. Prove that their order does not matter.

<details>
<summary>Worked argument</summary>

Let the current coefficient be Gaussian with mean $m$ and variance $v$. Observing $y=w+\epsilon$ with independent Gaussian noise variance $s^2$ adds $(y-w)^2/(2s^2)$ to the negative log density. Matching the quadratic and linear terms in $w$ gives

$$
(v')^{-1}=v^{-1}+s^{-2},\qquad m'/v'=m/v+y/s^2.\tag{6}
$$

The two sufficient quantities add, so order is irrelevant. Starting at $m=0,v=1$ gives final precision $1+1/2+1/2=2$ and mean $(2/2+4/2)/2=1.5$. A future noisy reading still has variance $0.5+2$.

</details>

[Full lecture and related problem](../lectures/08_bayesian_linear_regression.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Weight precision | Prior shrinkage | Unstable weak directions | Slopes nearly zero |
| Noise precision | Trust in observations | Overly wide intervals | Overconfidence |

**Strengths (Pros):**

- Analytic uncertainty
- Automatic shrinkage

**Weaknesses (Cons):**

- Sensitive to noise assumptions
- Dense covariance can be costly

**Time & Space Complexity:** Each dense solve costs $O(nd^2+d^3)$ time and $O(d^2)$ extra space. Mean prediction takes $O(d)$ time, variance $O(d^2)$ with $O(d^2)$ covariance storage.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Measure the fraction of new observations within 1.96 predictive standard deviations of their means. Compare with 95% over many rows.

**Before the experiment.** At what input do the plausible lines agree? Compare uncertainty about the mean with uncertainty about a new measurement.

**Practice:** [Open the Colab notebook](../notebooks/08_bayesian_linear_regression.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Leaving out fresh noise gives uncertainty about the mean response, which is too narrow for individual observations.
- **Related Topics:** [Ridge Regression (L2)](02_ridge_regression.md) · [Gaussian Processes](15_gaussian_processes.md) · [Relevance Vector Machines (RVM)](23_rvm.md)

#### Problems

1. How does this relate to ridge?
2. Update a scalar Gaussian prior with two independent readings of equal known variance. Prove that their order does not matter.
3. Start from a standard normal prior. Process readings 2 and 4 with variance 2 in both orders and compare with the joint posterior.

<details>
<summary>Check your reasoning</summary>

Dividing the posterior precision equation for the mean by $\beta$ yields $(X^\top X+(\alpha/\beta)I)m=X^\top y$. Ridge has the same point solution under matching intercept conventions.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/08_bayesian_linear_regression.ipynb)

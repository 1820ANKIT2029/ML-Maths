# 03.4e · Relevance Vector Machines (RVM)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/23_rvm.md) · [Worked matrix example](../lectures/23_rvm.md#worked-matrix-example) · [Colab notebook](../notebooks/23_rvm.ipynb)

### 1. The Big Picture (What & Why)

**Can the data decide which training points deserve their own basis function?**

- **What is it?** A relevance vector machine learns which training examples are useful as reference points. In regression, it also estimates uncertainty in the weights it keeps.
- **Why do we use it?** Kernel ridge usually predicts using every row. Separate prior strengths can suppress unnecessary basis functions and retain weight uncertainty.
- **Real-World Analogy:** Give each microphone an adjustable volume and turn off channels providing little extra information.
- **Best Used For:** Small nonlinear regression problems where a few representative centers may explain the response.

### 2. How It Works (Intuition & Algorithm)

1. Place a basis at each training row and start with finite prior precisions.
2. Fit the Gaussian posterior and update each precision using its weight and variance.
3. Drop high-precision bases, repeat and use the surviving posterior mean to predict.

### 3. Visual / Diagram

```text
candidate centers [a b c d] -> separate precisions
large precision at b,d      -> keep [a c] -> weighted sum
```

![Five candidate Gaussian basis functions are shown on the left. Two strongly suppressed weights are removed, leaving three active basis functions.](../diagrams/23_rvm.svg)

*This schematic shows pruning after precision updates. The horizontal position of each peak marks where a training example supplies a basis function.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $\Phi,\ \Phi_*$ | $n\times m,\ q\times m$ | Responses of $m$ active basis functions on $n$ training inputs and $q$ queries. |
| $w,\ \mu,\ S$ | $m\times1,\ m\times1,\ m\times m$ | Random basis weights, posterior mean and covariance. |
| $\alpha_j,\ A,\ \beta$ | $1,\ m\times m,\ 1$ | Prior precision of weight $j$, diagonal matrix of those precisions and observation noise precision. |
| $y,\ C$ | $n\times1,\ n\times n$ | Observed targets and their covariance after integrating over weights. |
| $\gamma_j$ | $1$ | Effective contribution of basis $j$. $S_{jj}$ is its posterior variance and $1/\alpha_j$ its prior variance. |

**Model / Hypothesis Equation (Normal Form):** $y_i=\sum_j w_j\phi_j(x_i)+\epsilon_i$ with basis responses $\phi_j$ and Gaussian noise of variance $\beta^{-1}$.

**Loss / Objective Function:** Maximize marginal likelihood, equivalently minimize $\frac12(\log\det C+y^\top C^{-1}y)$ up to constants, with $C=\beta^{-1}I_n+\Phi A^{-1}\Phi^\top$.

**How the equations follow**

Use independent priors $w_j\sim\mathcal N(0,\alpha_j^{-1})$ and Gaussian noise with variance $1/\beta$. A large $\alpha_j$ concentrates its weight near zero. Combining the prior and likelihood gives the quadratic terms

$$
w^\top(A+\beta\Phi^\top\Phi)w-2\beta w^\top\Phi^\top y.\tag{1}
$$

Match these to $(w-\mu)^\top S^{-1}(w-\mu)$ up to a constant. This determines the posterior precision and mean. At an evidence stationary point, $\alpha_j\mu_j^2=1-\alpha_j S_{jj}$. Reusing the current posterior on the right yields the iterative update below.

**Matrix form**

$$
S^{-1}=A+\beta\Phi^\top\Phi,\qquad \mu=\beta S\Phi^\top y\tag{2}
$$

$$
\gamma_j=1-\alpha_jS_{jj},\quad \alpha_j^{\rm new}=\gamma_j/\mu_j^2,\qquad \hat y_*=\Phi_*\mu\tag{3}
$$

Each $S_{jj}$ is a posterior variance. The factor $\gamma_j$ compares it with prior variance $1/\alpha_j$. The update estimates a separate shrinkage strength for each basis.

**Optimization / Update Rule:** Alternate the posterior and precision updates above, guarding against vanishing denominators. To estimate noise precision without a hyperprior, differentiate the log evidence in $\beta$. Its derivative is the posterior expectation of $n/(2\beta)-\|y-\Phi w\|^2/2$. At a finite stationary point this gives $n/\beta=\|y-\Phi\mu\|^2+\operatorname{tr}(\Phi S\Phi^\top)$. Taking the trace of $(A+\beta\Phi^\top\Phi)S=I$ yields $\beta\operatorname{tr}(\Phi S\Phi^\top)=\sum_j\gamma_j$. Substituting and using current posterior estimates gives $\beta\leftarrow(n-\sum_j\gamma_j)/\|y-\Phi\mu\|^2$ when the residual norm is positive. ARDRegression uses additional hyperprior terms.

**Worked example**

$$
\Phi=I_2,\quad A=I_2,\quad \beta=1,\quad y=\begin{bmatrix}2\\0.2\end{bmatrix}\tag{4}
$$

$$
S=\tfrac12 I_2,\quad \mu=\begin{bmatrix}1\\0.1\end{bmatrix},\quad \alpha^{\rm new}=\begin{bmatrix}0.5/1^2\\0.5/0.1^2\end{bmatrix}=\begin{bmatrix}0.5\\50\end{bmatrix}\tag{5}
$$

Both bases have $\gamma_j=0.5$. The smaller posterior mean produces a much larger next precision. On the next fit that weight is pulled harder toward zero. This example shows a single fixed-point update.

**Trace one matrix entry**

![Apply the posterior covariance to the data. Posterior S (2 by 2) times Response y (2 by 1) gives Mean μ (2 by 1). Row 2, column 1 gives 0.1.](../diagrams/matrix/23_rvm.svg)

Both posterior variances equal 1/2. The much smaller second mean drives its next precision up to 50.

**Key Assumptions:** A sparse basis expansion and roughly Gaussian noise are plausible. Evidence optimization may find a local optimum.

#### Further analysis

**What happens to a basis function as its prior precision grows?**

Take one basis column with unit observation noise variance. Derive its posterior mean, variance and effective contribution as the prior precision tends to infinity.

<details>
<summary>Worked argument</summary>

Let $v$ denote the basis column, $y$ the response, and $w$ its weight with Gaussian prior precision $\alpha$. Completing the square in $\|y-vw\|^2+\alpha w^2$ gives

$$
S=(\alpha+v^\top v)^{-1},\qquad m=S v^\top y,\qquad \gamma=1-\alpha S=\frac{v^\top v}{\alpha+v^\top v}.\tag{6}
$$

Here $S$ is posterior variance, $m$ is posterior mean and $\gamma$ measures the effective degree of freedom. All three approach zero. Removing this basis then changes the predicted mean by very little for bounded query features.

</details>

[Full lecture and related problem](../lectures/23_rvm.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| threshold_lambda | Precision for pruning | Drops useful centers | Keeps redundant bases |
| RBF gamma | Basis locality | Near-duplicate columns | Poor generalization across gaps |

**Strengths (Pros):**

- Can retain few bases
- Models weight uncertainty

**Weaknesses (Cons):**

- Repeated matrix solves
- Sensitive to initialization

**Time & Space Complexity:** For $m$ active centers each dense update uses $O(nm^2+m^3)$ time and $O(nm+m^2)$ space. A pruned RBF predictor costs $O(md)$ time and storage for $d$ features. The demonstration still computes all $n$ kernels per query, taking $O(nd)$ time and model storage.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator. The notebook’s quick fit uses automatic relevance determination (ARD) as a regression variant of the RVM with one kernel per training row. Each basis uses $\phi_j(x)=\exp(-\|x-x_j\|^2)$ in standardized coordinates.

**Sanity Check:** Count nonzero ARD weights and plot the corresponding training centers over the fitted curve. Compare test MAE with kernel ridge.

**Before the experiment.** Keep the basis and noise fixed. Which target magnitudes lead to the largest next precision?

**Practice:** [Open the Colab notebook](../notebooks/23_rvm.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** A relevance vector survives a prior precision update. A support vector arises from a margin or tube constraint.
- **Related Topics:** [Bayesian Linear Regression](08_bayesian_linear_regression.md) · [Kernel Ridge Regression](22_kernel_ridge.md) · [Support Vector Regression (SVR)](20_svr.md)

#### Problems

1. What should an implementation do if a posterior mean approaches zero?
2. Take one basis column with unit observation noise variance. Derive its posterior mean, variance and effective contribution as the prior precision tends to infinity.
3. For a two-entry basis column, compare the posterior statistics at three precision values and verify the shrinkage limit numerically.

<details>
<summary>Check your reasoning</summary>

The ratio becomes numerically unstable. Guard the denominator and check the updated precision before pruning a column. A small posterior mean alone does not justify deleting the basis.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/23_rvm.ipynb)

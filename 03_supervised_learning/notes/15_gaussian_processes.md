# 03.3c · Gaussian Processes

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/15_gaussian_processes.md) · [Worked matrix example](../lectures/15_gaussian_processes.md#worked-matrix-example) · [Colab notebook](../notebooks/15_gaussian_processes.ipynb)

### 1. The Big Picture (What & Why)

**Why should a prediction become less certain as it moves away from observed inputs?**

- **What is it?** A Gaussian process describes a range of plausible curves. Observations narrow that range at nearby inputs according to a chosen rule for similarity.
- **Why do we use it?** A smooth curve alone gives no indication of where measurements are scarce. A covariance model gives uncertainty at each query.
- **Real-World Analogy:** Measurements on nearby weather stations help estimate temperatures between them.
- **Best Used For:** Small, low-dimensional regression datasets such as expensive laboratory measurements.

### 2. How It Works (Intuition & Algorithm)

1. Specify a mean, kernel and noise variance.
2. Form and factor the training covariance matrix.
3. Condition on observed targets to obtain joint means and variances at new points.

### 3. Visual / Diagram

```text
observations:  *  *  *            *
query:            ^       ^
typical spread: small   larger in gap
```

![A noisy reading of 3 at zero yields a posterior mean of 2 at that location. A one-standard-deviation band narrows near the reading and widens with distance.](../diagrams/15_gaussian_processes.svg)

*The signal variance is 1 and the noise variance is 0.5. A distant input shares little covariance with the observation, so its prediction returns toward the prior mean of zero.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $n$ counts observed inputs. The subscript $*$ marks a query and $**$ pairs queries with one another.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $f,\ k$ | $\text{functions}$ | Unknown signal and kernel. $k(x,z)$ is the prior covariance of the signal at inputs $x,z$. |
| $y,\ \sigma^2$ | $n\times1,\ 1$ | Measured responses and independent noise variance. $I_n$ is the identity matrix. |
| $K,\ C$ | $n\times n$ | Training signal covariance $K_{ij}=k(x_i,x_j)$ and noisy covariance $C=K+\sigma^2I_n$. |
| $K_*,\ K_{**}$ | $n\times q,\ q\times q$ | Covariances from training to $q$ query inputs and between query inputs. |
| $f_*,\ m_*,\ V_*$ | $q\times1,\ q\times1,\ q\times q$ | Unknown query signals, conditional means and conditional covariance. $\det$ denotes determinant. |

**Model / Hypothesis Equation (Normal Form):** $y_i=f(x_i)+\epsilon_i$ with $f\sim\mathcal{GP}(0,k)$ and independent noise $\epsilon_i\sim\mathcal N(0,\sigma^2)$. The kernel $k$ gives function covariances.

**Loss / Objective Function:** To tune the kernel minimize negative log marginal likelihood $\frac12 y^\top C^{-1}y+\frac12\log\det C+\frac n2\log(2\pi)$. The determinant accounts for the spread of the prior over possible observations.

**How the equations follow**

A Gaussian process makes every finite collection of signal values jointly Gaussian. To isolate the part of $f_*$ that the measurements explain, subtract a linear predictor $Ay$ and require the remainder to be uncorrelated with $y$.

$$
\operatorname{Cov}(f_*-Ay,y)=K_*^\top-AC=0\quad\Rightarrow\quad A=K_*^\top C^{-1}.\tag{1}
$$

Joint Gaussianity makes this remainder independent of $y$. Its mean is zero, leaving $Ay$ as the conditional prediction. Expanding its covariance gives $K_{**}-AK_*$. The subtracted term is the uncertainty removed by observing the data.

**Matrix form**

$$
C=K+\sigma^2 I_n,\quad \begin{bmatrix}y\\f_*\end{bmatrix}\sim\mathcal N\left(0,\begin{bmatrix}C&K_*\\K_*^\top&K_{**}\end{bmatrix}\right)\tag{2}
$$

$$
m_*=K_*^\top C^{-1}y,\qquad V_*=K_{**}-K_*^\top C^{-1}K_*\tag{3}
$$

Solve $Cu=y$ and $CB=K_*$. The posterior mean becomes $K_*^\top u$ and the reduction from prior variance is $K_*^\top B$.

**Optimization / Update Rule:** Factor $C$ by Cholesky and solve the systems above. The notebook’s quick fit fixes kernel and noise parameters. Add $\sigma^2 I_q$ to $V_*$ for future noisy observations.

**Worked example**

$$
\operatorname{Cov}\begin{pmatrix}y\\f_*\end{pmatrix}=\begin{bmatrix}1.5&0.5\\0.5&1\end{bmatrix},\qquad y=3\tag{4}
$$

$$
m_*=\frac{0.5}{1.5}(3)=1,\quad V_*=1-\frac{0.5^2}{1.5}=\frac56\tag{5}
$$

The covariance of 0.5 connects the new point to the observation. A future noisy response has variance $5/6+1/2=4/3$. Use a Cholesky solve for $C$ instead of explicitly computing its inverse.

**Trace one matrix entry**

![Eliminate the covariance with the measurement. Transform T (2 by 2) times Joint covariance (2 by 2) gives First product (2 by 2). Row 2, column 1 gives 0.](../diagrams/matrix/15_gaussian_processes.svg)

The second row of $T$ forms $f_*-y/3$. Its covariance with $y$ is $0.5-1.5/3=0$. Multiplication on the right by the transpose of T completes the covariance transformation.

**Key Assumptions:** The kernel should represent plausible smoothness. Independent Gaussian noise gives the exact formulas here.

#### Further analysis

**What is gained by measuring the same location again?**

A latent function value has prior variance one. Each measurement adds independent zero-mean Gaussian noise with variance two. Derive the remaining variance after m repeated measurements at that location.

<details>
<summary>Worked argument</summary>

With $m$ measurements the covariance matrix is $K=\mathbf1\mathbf1^\top+2I_m$. The cross covariance of the latent value with the measurements is $\mathbf1$. Since $K\mathbf1=(m+2)\mathbf1$, conditioning gives

$$
\operatorname{Var}(f\mid y)=1-\mathbf1^\top K^{-1}\mathbf1=1-\frac{m}{m+2}=\frac{1}{1+m/2}.\tag{6}
$$

Information increases by one half per independent reading. Latent variance tends to zero, but another measurement still carries noise variance two.

</details>

[Full lecture and related problem](../lectures/15_gaussian_processes.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| length_scale | Correlation range | Spiky predictions | Smooths away variation |
| alpha | Noise variance | Unstable interpolation | Data have little effect |

**Strengths (Pros):**

- Predictive distributions
- Flexible covariance choices

**Weaknesses (Cons):**

- Cubic exact fit
- Kernel-sensitive intervals

**Time & Space Complexity:** For fixed input width fit in $O(n^3)$ time and $O(n^2)$ storage. One mean costs $O(n)$ and one variance $O(n^2)$ time using the stored factor and $O(n)$ workspace.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot mean plus or minus two standard deviations. Compare the latent band with the noise-inclusive band before checking observation coverage.

**Before the experiment.** With only one observation, can enlarging the length scale change the posterior mean at the observed point?

**Practice:** [Open the Colab notebook](../notebooks/15_gaussian_processes.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Confusing noise standard deviation with variance changes the diagonal. A noise level of 0.2 gives alpha 0.04.
- **Related Topics:** [Bayesian Linear Regression](08_bayesian_linear_regression.md) · [Kernel Ridge Regression](22_kernel_ridge.md) · [Radial Basis Function Networks (RBF)](42_rbf_network.md)

#### Problems

1. If the observed target doubles, does the posterior variance double?
2. A latent function value has prior variance one. Each measurement adds independent zero-mean Gaussian noise with variance two. Derive the remaining variance after m repeated measurements at that location.
3. Build the covariance of repeated observations. Compare Gaussian conditioning against scalar precision addition for several sample sizes.

<details>
<summary>Check your reasoning</summary>

No. With fixed kernel and noise parameters, the covariance formula does not contain $y$. The zero-prior-mean prediction doubles.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/15_gaussian_processes.ipynb)

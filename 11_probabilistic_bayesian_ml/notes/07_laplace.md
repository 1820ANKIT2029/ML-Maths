# 11.1g · Laplace Approximation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_laplace.md) · [Lecture](../lectures/07_laplace.md) · [Notebook](../notebooks/07_laplace.ipynb)

### 1. The Big Picture (What & Why)

**Can local curvature near the most probable parameter describe uncertainty?**

Laplace approximation fits a Gaussian at a posterior mode. A steep fall away from the mode produces a narrow Gaussian. The method is useful when an optimizer is available and one smooth peak dominates the posterior.

### 2. How It Works (Intuition & Algorithm)

~~~text
Minimize negative log posterior
      |
      v
Measure curvature in parameter directions
      |
      v
Invert the local precision and propagate uncertainty
~~~

### 3. Visual / Diagram

![Laplace Approximation · A Gaussian centered at the left mode can describe its local shape while overlooking a distant peak. Heights are scaled for comparison.](../diagrams/07_laplace.svg)

A Gaussian centered at the left mode can describe its local shape while overlooking a distant peak. Heights are scaled for comparison.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\theta$ | d-dimensional parameter column |
| $D$ | observed dataset |
| $F$ | negative log joint density |
| $\hat\theta$ | maximum a posteriori estimate |
| $H$ | Hessian at that estimate |
| $\delta$ | parameter displacement |

$$
F(\theta)=-\log p(D,\theta),\qquad F(\hat\theta+\delta)\approx F(\hat\theta)+\tfrac12\delta^\top H\delta,\quad H=\nabla^2F(\hat\theta)\tag{1}
$$

At an interior mode the first derivative vanishes. Exponentiating the negative quadratic gives a Gaussian kernel. If H is positive definite, diagonalizing it shows that eigenvalue $\lambda$ gives variance $1/\lambda$ along its eigenvector. Integrating this kernel also approximates the evidence.

$$
q=\mathcal N(\hat\theta,H^{-1}),\qquad \log p(D)\approx -F(\hat\theta)+\tfrac d2\log(2\pi)-\tfrac12\log\det H\tag{2}
$$

Keep the joint density's normalizing constants when estimating evidence. Fit the mode by Newton steps solving $\nabla^2F(\theta)\Delta=-\nabla F(\theta)$ with line search as needed. Use a Cholesky factor of H for solves and determinants. A singular Hessian requires diagnosing identifiability or a boundary mode.

#### Worked example

Multiply **Hessian** by **Covariance**. Predict the shape of **Identity** and compute its top-left entry.

![Hessian times Covariance gives Identity](../diagrams/matrix/07_laplace.svg)

$$
\begin{bmatrix}3&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2/5&-1/5\\-1/5&3/5\end{bmatrix}=\begin{bmatrix}1&0\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(3)(2/5) + (1)(-1/5)=1$. The covariance has off-diagonal value minus one fifth. Inverting just the diagonal of the Hessian would give one third and one half, missing the coupling.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Prior precision | regularizing curvature | ill-conditioned directions | posterior dominated by prior |

**Strength.** Reuses a fitted mode and gives analytic Gaussian moments.

**Assumptions and limitations.** Local curvature misses multiple modes and skewness. The result depends on parameterization.

**Time and space.** A dense Hessian needs $O(d^2)$ space and $O(d^3)$ factorization time beyond fitting. A variance solve then takes $O(d^2)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit a quadratic at a Gamma mode and compare its density against the exact distribution on a grid extending below zero.

**Sanity check.** Report both means and the approximate probability below zero. The tail discrepancy should be visible.

[Open the problem set](../notebooks/07_laplace.ipynb)

### 7. Interview / Exam One-Liners & Connections

**When is the approximation exact?**

<details>
<summary>Worked solution</summary>

When the negative log posterior is globally quadratic on the full parameter space and its Hessian is positive definite.

</details>

**Related topics.** [Expectation Propagation](../notes/04_expectation_propagation.md) · [Last-Layer Laplace](../notes/12_last_layer_laplace.md) · [Gaussian Process Classification](../notes/16_gp_classification.md)

Further reading · [Laplace](https://arxiv.org/abs/2106.14806) · [GPML](https://gaussianprocess.org/gpml/chapters/)

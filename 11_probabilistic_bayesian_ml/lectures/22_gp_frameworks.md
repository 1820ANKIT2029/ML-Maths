# 11.3h · GPyTorch and GPflow

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/22_gp_frameworks.md) · [Lecture](../lectures/22_gp_frameworks.md) · [Notebook](../notebooks/22_gp_frameworks.ipynb)

**Syllabus coverage.** GPyTorch, GPflow

## 1. How do you know that two GP libraries implement the same statistical model?

GPyTorch builds Gaussian processes with PyTorch and GPflow uses TensorFlow. Before comparing optimizers, fix the mean, kernel, likelihood, data types and hyperparameters. A small Cholesky calculation then acts as a numerical reference for both libraries.

![GPyTorch and GPflow · Both libraries should reproduce the same latent posterior under matched settings. The observation predictive variance includes one additional noise term.](../diagrams/22_gp_frameworks.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $K$ | n by n training Gram matrix |
| $K_*$ | n by m cross covariance |
| $K_{**}$ | m by m test Gram matrix |
| $\nu$ | observation variance |
| $L$ | lower Cholesky factor |
| $V$ | whitened cross covariance |
| $y$ | n targets |

$$
LL^\top=K+\nu I,\quad b=L^{-1}y,\quad V=L^{-1}K_*,\qquad \mu_*=V^\top b,\quad \Sigma_*=K_{**}-V^\top V\tag{1}
$$

Use zero mean and the same squared-exponential length scale in both libraries. Kernel amplitude parameters specify variance in this setup. In GPyTorch, evaluate the exact model in evaluation mode for latent predictions and apply the likelihood for observations. In GPflow choose the corresponding latent or observation prediction method. Keep a single output axis explicit when comparing arrays.

$$
\log p(y\mid X)=-\frac12 b^\top b-\sum_i\log L_{ii}-\frac n2\log(2\pi),\qquad \Sigma_{\rm obs}=\Sigma_*+\nu I\tag{2}
$$

Triangular solves implement inverse actions. The log determinant simplifies because $\det(LL^\top)$ is the squared product of the diagonal. For learning, differentiate the negative log evidence with respect to kernel and likelihood parameters. Compare total versus per-observation losses and any prior terms before interpreting library differences.

## 3. A worked example

Multiply **Whitened cross transpose** by **Whitened targets**. Predict the shape of **Posterior means** and compute its top-left entry.

![Whitened cross transpose times Whitened targets gives Posterior means](../diagrams/matrix/22_gp_frameworks.svg)

$$
\begin{bmatrix}1/2&1/4\\0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}3/4\\-1/2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (1/4)(-1)=3/4$. The two queries have means 0.75 and minus 0.5. With unit prior diagonal their latent variances are 11/16 and 3/4. Adding noise changes each variance while leaving both means unchanged.

### How should standardized outputs be restored?

If a model fits standardized targets $z=(y-c)/s$ with positive training scale s, apply the inverse transform to the entire predictive law.

$$
E[y_*]=c+sE[z_*],\qquad \operatorname{Cov}(y_*)=s^2\operatorname{Cov}(z_*)\tag{4}
$$

With scale three, multiply variance by nine. Adding the training mean shifts predictions but has no effect on covariance.

## 4. What if two models agree on means but differ by a constant in the variance?

First check whether one returned the latent variance and the other the observation variance. Then inspect likelihood noise, jitter and target scaling.

### Why match array shapes explicitly?

Subtracting a length-n vector and an n by one array can broadcast to an n by n matrix. Flatten only a confirmed singleton output dimension.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Observation variance | measurement uncertainty | unstable interpolation | prior dominates |

**Strength.** A shared reference separates statistical choices from numerical implementation.

**Assumptions and limitations.** Numerical jitter stabilizes factorization. It has a different role from observation noise. Compare precision and approximation settings.

**Time and space.** Dense exact inference uses $O(n^3)$ time and $O(n^2)$ storage. Methods based on iterative solves have different accuracy and cost trade-offs.

## 6. Experiment

Reproduce a fixed one-dimensional GP posterior in NumPy. Compare installed GPyTorch and GPflow backends against the same reference, without optimizing any parameters.

<details>
<summary>Worked solution</summary>

Latent means and variances should match to numerical tolerance. Each observation variance should exceed its latent counterpart by the specified noise variance.

</details>

## 7. Problem set

1. What if two models agree on means but differ by a constant in the variance?
2. Why match array shapes explicitly?
3. Reproduce a fixed one-dimensional GP posterior in NumPy. Compare installed GPyTorch and GPflow backends against the same reference, without optimizing any parameters.

[Open the problem set](../notebooks/22_gp_frameworks.ipynb) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md) · [Sparse Gaussian Processes · FITC and VFE](../notes/17_sparse_gp.md) · [Gaussian Process Kernel Design](../notes/21_kernel_design.md)

Further reading · [GPyTorch](https://docs.gpytorch.ai/en/stable/examples/01_Exact_GPs/Simple_GP_Regression.html) · [GPflow](https://gpflow.github.io/GPflow/develop/api/gpflow/models/index.html) · [GPML](https://gaussianprocess.org/gpml/chapters/)

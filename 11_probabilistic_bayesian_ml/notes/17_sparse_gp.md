# 11.3c · Sparse Gaussian Processes · FITC and VFE

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/17_sparse_gp.md) · [Lecture](../lectures/17_sparse_gp.md) · [Notebook](../notebooks/17_sparse_gp.ipynb)

### 1. The Big Picture (What & Why)

**How can a GP use thousands of data points without factoring their full covariance?**

Sparse Gaussian processes use a smaller set of inducing variables to summarize the function. Imagine recording a smooth curve at strategically placed landmarks. The two approximations here differ in how they account for what the landmarks fail to capture.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose inducing inputs and kernel parameters
      |
      v
Project training covariance through the inducing variables
      |
      v
Fit the approximation and inspect residual uncertainty
~~~

### 3. Visual / Diagram

![Sparse Gaussian Processes · FITC and VFE · The low-rank component passes information through a small set of inducing values. Exact kernel covariances can connect every input to every inducing point.](../diagrams/17_sparse_gp.svg)

The low-rank component passes information through a small set of inducing values. Exact kernel covariances can connect every input to every inducing point.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X,Z$ | n training and m inducing inputs |
| $u=f(Z)$ | inducing values |
| $K$ | training covariance |
| $K_{XZ},K_{ZZ}$ | cross and inducing covariances |
| $Q$ | low-rank projected covariance |
| $R$ | residual covariance |
| $\sigma^2$ | observation noise variance |

$$
Q=K_{XZ}K_{ZZ}^{-1}K_{ZX},\quad R=K-Q,\qquad C_{\rm FITC}=Q+\operatorname{diag}(\operatorname{diag}(R))+\sigma^2 I\tag{1}
$$

Conditioning on u gives a linear conditional mean and residual R. Fully independent training conditional (FITC) discards off-diagonal residual dependence while keeping the marginal variance at each training point. Optimize the resulting Gaussian log likelihood. Here the inner diagonal operation extracts entries and the outer forms a matrix.

$$
\mathcal L_{\rm VFE}=\log\mathcal N(y;0,Q+\sigma^2I)-\frac{\operatorname{tr}(R)}{2\sigma^2}\tag{2}
$$

Variational free energy (VFE) retains the exact conditional and approximates the inducing posterior. The expected squared residual under that conditional adds the trace penalty. This collapsed lower bound applies to Gaussian noise after optimizing the Gaussian variational distribution. Maximize over kernel and inducing parameters using low-rank solves.

#### Worked example

Multiply **Whitened features** by **Transpose**. Predict the shape of **Projected covariance** and compute its top-left entry.

![Whitened features times Transpose gives Projected covariance](../diagrams/matrix/17_sparse_gp.svg)

$$
\begin{bmatrix}1\\1/2\\0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1/2&0\end{bmatrix}=\begin{bmatrix}1&1/2&0\\1/2&1/4&0\\0&0&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1)=1$. For training kernel diagonal (1,1,1), the unexplained diagonal is (0,0.75,1). With noise variance 0.5 the trace penalty is 1.75. The last point is poorly covered by the inducing feature.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Inducing count | rank budget | large residual trace | approaches exact cost |

**Strength.** Can reduce computation while learning inducing locations.

**Assumptions and limitations.** Poor placements can hide sharp local variation. FITC can treat approximation error like input-dependent noise.

**Time and space.** For $m\ll n$ dense low-rank training costs $O(nm^2+m^3)$ time and $O(nm+m^2)$ storage. One predictive variance typically costs $O(m^2)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Use nested inducing sets and compare FITC evidence, the VFE bound and exact evidence. Form dense matrices only for this small reference computation.

**Sanity check.** The VFE value should stay below exact evidence within numerical tolerance. Inspect the trace as landmarks are added.

[Open the problem set](../notebooks/17_sparse_gp.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is the FITC log likelihood a lower bound on the exact evidence?**

<details>
<summary>Worked solution</summary>

It is the evidence of an altered covariance model. The variational bound has the lower-bound guarantee for the original Gaussian model.

</details>

**Related topics.** [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md) · [Deep Gaussian Processes](../notes/18_deep_gp.md)

Further reading · [VFE](https://proceedings.mlr.press/v5/titsias09a.html) · [FITC](https://jmlr.org/papers/v6/quinonero-candela05a.html)

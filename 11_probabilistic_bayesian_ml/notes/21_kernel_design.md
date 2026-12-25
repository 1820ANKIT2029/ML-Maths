# 11.3g · Gaussian Process Kernel Design

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/21_kernel_design.md) · [Lecture](../lectures/21_kernel_design.md) · [Notebook](../notebooks/21_kernel_design.ipynb)

### 1. The Big Picture (What & Why)

**Which functions should look plausible before seeing any observations?**

A kernel converts assumptions about smoothness, repetition and trend into a covariance matrix. Adding kernels models independent components. Multiplying kernels makes similarity depend on several conditions at once. This choice shapes extrapolation far beyond the observed region.

### 2. How It Works (Intuition & Algorithm)

~~~text
Identify meaningful input distances and repeating structure
      |
      v
Compose valid kernels and inspect prior samples
      |
      v
Fit on training data and test the implied extrapolation
~~~

### 3. Visual / Diagram

![Gaussian Process Kernel Design · A periodic kernel repeats every two units. Multiplying it by a smooth envelope of length three weakens long-range recurrence.](../diagrams/21_kernel_design.svg)

A periodic kernel repeats every two units. Multiplying it by a smooth envelope of length three weakens long-range recurrence.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $r$ | absolute input separation |
| $\ell$ | positive radial length scale |
| $p$ | period |
| $s$ | positive periodic smoothness scale |
| $a$ | positive signal standard deviation |
| $K_1,K_2$ | Gram matrices on a common set of inputs |

$$
k_R(r)=a^2e^{-r^2/(2\ell^2)},\qquad k_P(r)=\exp\left(-\frac{2\sin^2(\pi r/p)}{s^2}\right)\tag{1}
$$

The radial basis function (RBF) declines with squared distance. The periodic kernel is an RBF on a circle, because the squared chord distance is $4\sin^2(\pi r/p)$. The amplitude a sets the marginal standard deviation of the radial component. The product $k_Rk_P$ allows cycles to evolve.

$$
K_{\rm sum}=K_1+K_2,\quad K_{\rm product}=K_1\odot K_2,\quad \log p(y\mid X)=-\tfrac12 y^\top C^{-1}y-\tfrac12\log\det C-\tfrac n2\log(2\pi)\tag{2}
$$

Here $C=K+\sigma^2I$ includes noise for n zero-mean observations y. Nonnegative weighted sums preserve positive semidefiniteness, as do entrywise products by the Schur product theorem. Maximize training evidence over log hyperparameters with several starts. Validate assumptions using held-out data and residuals.

#### Worked example

Multiply **Feature map** by **Transpose**. Predict the shape of **Linear plus bias** and compute its top-left entry.

![Feature map times Transpose gives Linear plus bias](../diagrams/matrix/21_kernel_design.svg)

$$
\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1&1\\0&1&2\end{bmatrix}=\begin{bmatrix}1&1&1\\1&2&3\\1&3&5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. Each input t maps to (1,t). The resulting kernel is $1+tt'$. The last diagonal entry equals five. Unlike a stationary kernel the variance changes with absolute input position.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Length scale | distance over which observations interact | noise-like changes | excessive smoothing |

**Strength.** Compositions express interpretable priors.

**Assumptions and limitations.** Several components can explain the same variation. Inspect priors and check whether the data span enough cycles.

**Time and space.** Computing an n by n dense Gram matrix for d-dimensional RBF inputs costs $O(n^2d)$ work and $O(n^2)$ storage before fitting.

### 6. Practical Checks & Companion Notebook

**Experiment.** Construct radial, periodic and locally periodic Gram matrices. Check eigenvalues and draw one prior function from each with common base noise.

**Sanity check.** The exactly periodic sample should nearly repeat at the period. A local envelope permits cycles to differ.

[Open the problem set](../notebooks/21_kernel_design.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is every symmetric matrix a valid covariance?**

<details>
<summary>Worked solution</summary>

No. Every quadratic form must be nonnegative. A negative eigenvalue beyond numerical tolerance gives an impossible negative variance in some direction.

</details>

**Related topics.** [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md) · [Convolutional Gaussian Processes](../notes/19_convolutional_gp.md) · [GPyTorch and GPflow](../notes/22_gp_frameworks.md)

Further reading · [GPML](https://gaussianprocess.org/gpml/chapters/)

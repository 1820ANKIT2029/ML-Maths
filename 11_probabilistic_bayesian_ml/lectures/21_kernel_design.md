# 11.3g · Gaussian Process Kernel Design

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/21_kernel_design.md) · [Lecture](../lectures/21_kernel_design.md) · [Notebook](../notebooks/21_kernel_design.ipynb)

**Syllabus coverage.** Kernel design

## 1. Which functions should look plausible before seeing any observations?

A kernel converts assumptions about smoothness, repetition and trend into a covariance matrix. Adding kernels models independent components. Multiplying kernels makes similarity depend on several conditions at once. This choice shapes extrapolation far beyond the observed region.

![Gaussian Process Kernel Design · A periodic kernel repeats every two units. Multiplying it by a smooth envelope of length three weakens long-range recurrence.](../diagrams/21_kernel_design.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Feature map** by **Transpose**. Predict the shape of **Linear plus bias** and compute its top-left entry.

![Feature map times Transpose gives Linear plus bias](../diagrams/matrix/21_kernel_design.svg)

$$
\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1&1\\0&1&2\end{bmatrix}=\begin{bmatrix}1&1&1\\1&2&3\\1&3&5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. Each input t maps to (1,t). The resulting kernel is $1+tt'$. The last diagonal entry equals five. Unlike a stationary kernel the variance changes with absolute input position.

### Why does an entrywise product define a kernel?

Represent two feature maps by vectors u and v. Use all pairwise products of their coordinates as a new tensor-product feature map.

$$
\langle u(x)\otimes v(x),u(z)\otimes v(z)\rangle=\langle u(x),u(z)\rangle\langle v(x),v(z)\rangle\tag{4}
$$

The product is an inner product in a larger space. An ordinary matrix product of Gram matrices need not even be symmetric.

## 4. Is every symmetric matrix a valid covariance?

No. Every quadratic form must be nonnegative. A negative eigenvalue beyond numerical tolerance gives an impossible negative variance in some direction.

### Can a valid covariance be singular?

Yes. The worked feature matrix has only two columns and three rows, so its Gram matrix has rank at most two. Measurement noise or small numerical jitter can make a solve possible.

### Why the base kernels are valid

For the RBF kernel, write $c(x)=a\exp(-\|x\|^2/(2\ell^2))$. Expanding the exponential gives
$$
k_R(\|x-z\|)=c(x)c(z)\sum_{j=0}^{\infty}\frac{(x^\top z)^j}{j!\,\ell^{2j}}.
$$
Each power is an inner product of tensor powers, including the constant at $j=0$. Every partial sum gives a positive semidefinite Gram matrix, so every quadratic form stays nonnegative in the limit. For scalar times and $p>0$, map $t$ to $(\cos(2\pi t/p),\sin(2\pi t/p))$ and use the same argument with amplitude one and length scale $s$. The squared chord length follows from $2-2\cos(2\pi r/p)=4\sin^2(\pi r/p)$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Length scale | distance over which observations interact | noise-like changes | excessive smoothing |

**Strength.** Compositions express interpretable priors.

**Assumptions and limitations.** Several components can explain the same variation. Inspect priors and check whether the data span enough cycles.

**Time and space.** Computing an n by n dense Gram matrix for d-dimensional RBF inputs costs $O(n^2d)$ work and $O(n^2)$ storage before fitting.

## 6. Experiment

Construct radial, periodic and locally periodic Gram matrices. Check eigenvalues and draw one prior function from each with common base noise.

<details>
<summary>Worked solution</summary>

The exactly periodic sample should nearly repeat at the period. A local envelope permits cycles to differ.

</details>

## 7. Problem set

1. Is every symmetric matrix a valid covariance?
2. Can a valid covariance be singular?
3. Construct radial, periodic and locally periodic Gram matrices. Check eigenvalues and draw one prior function from each with common base noise.

[Open the problem set](../notebooks/21_kernel_design.ipynb) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md) · [Convolutional Gaussian Processes](../notes/19_convolutional_gp.md) · [GPyTorch and GPflow](../notes/22_gp_frameworks.md)

Further reading · [GPML](https://gaussianprocess.org/gpml/chapters/)

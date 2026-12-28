# 11.3d · Deep Gaussian Processes

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/18_deep_gp.md) · [Lecture](../lectures/18_deep_gp.md) · [Notebook](../notebooks/18_deep_gp.ipynb)

**Syllabus coverage.** Deep GPs

## 1. What changes when one random function feeds another?

A deep Gaussian process (DGP) composes random functions. The first layer learns a new input geometry and the second maps it to outputs. Uncertainty in hidden coordinates changes which inputs the next layer considers similar.

![Deep Gaussian Processes · Two plausible maps of the same inputs create two different covariance matrices for the next layer. Each draw preserves dependence across inputs.](../diagrams/18_deep_gp.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n input rows |
| $H$ | n by d random hidden features |
| $K_1,K_2$ | layer covariance matrices |
| $f$ | n latent outputs |
| $U_\ell$ | inducing values in layer ell |
| $q$ | variational distribution |
| $y_i$ | observed target |

$$
H_{:j}\sim\mathcal N(0,K_1(X,X)),\quad f\mid H\sim\mathcal N(0,K_2(H,H)),\quad \operatorname{Cov}(f)=E_H[K_2(H,H)]\tag{1}
$$

Take independent hidden columns for this example. The conditional mean is zero, so the between-mean covariance term vanishes. Marginalizing H mixes Gaussian covariances, generally producing a non-Gaussian joint law. Replacing H by its mean can erase distinctions learned by the first layer.

$$
\mathcal L=\sum_i E_q[\log p(y_i\mid f_i)]-\sum_\ell\mathrm{KL}(q(U_\ell)\|p(U_\ell))\tag{2}
$$

Use a factorized inducing posterior and retain the conditional GP maps between layers. Reparameterize Gaussian draws with a covariance factor, propagate them forward and ascend stochastic estimates of the bound. Each layer needs its own kernel and inducing inputs.

## 3. A worked example

Multiply **Hidden coordinates** by **Transpose**. Predict the shape of **Linear outer kernel** and compute its top-left entry.

![Hidden coordinates times Transpose gives Linear outer kernel](../diagrams/matrix/18_deep_gp.svg)

$$
\begin{bmatrix}1&0\\1&1\\0&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1&0\\0&1&2\end{bmatrix}=\begin{bmatrix}1&1&0\\1&2&2\\0&2&4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. For a linear second kernel the first and third points have zero covariance conditional on this draw. Another draw of H can change the result. The diagonal contains squared feature lengths.

### What is the marginal fourth moment of a simple composition?

Let independent standard normals A and B represent a scalar hidden value and a linear output weight. The product Y has mean zero and unit variance.

$$
E[Y^4]=E[A^4]E[B^4]=3\cdot3=9\tag{4}
$$

A standard normal has fourth moment three. Equal first and second moments do not determine the distribution outside the Gaussian family.

## 4. Is a composition of Gaussian processes necessarily a GP?

No. Conditional Gaussianity at each layer does not guarantee joint Gaussianity after integrating random hidden features.

### Why draw correlated hidden values for nearby inputs?

Independent pointwise draws break the dependence encoded by the first kernel. This changes the distribution of pairwise distances and hence outer covariances.

### Factor the bound

Write $T$ for the product of the conditional layer densities given their inputs and inducing variables. With separate inducing priors and a conditionally factorized likelihood, the joint density is $T\prod_\ell p(U_\ell)\prod_i p(y_i\mid f_i)$ and the variational density is $T\prod_\ell q(U_\ell)$. Apply Jensen's inequality to the evidence expressed as an expectation of their ratio under the variational law, assuming common support. The two factors $T$ cancel. The expected log ratio then separates into the likelihood sum and one negative KL per layer.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Hidden width | dimension of learned coordinates | bottleneck loses structure | more latent GPs to fit |

**Strength.** Learns input-dependent similarity with uncertainty in the mapping.

**Assumptions and limitations.** Several latent layers can be weakly identified. Check for collapsed features and compare a shallow GP.

**Time and space.** One exact sample through d independent hidden outputs with shared kernel costs $O(n^3+dn^2)$ and $O(n^2+nd)$ storage before additional layers.

## 6. Experiment

Sample two correlated hidden coordinates and pass them through a linear and a radial outer kernel. Compare an average kernel with the kernel at the mean.

<details>
<summary>Worked solution</summary>

A radial kernel evaluated at two identical mean coordinates equals one. Averaging over uncertain differences gives a smaller value.

</details>

## 7. Problem set

1. Is a composition of Gaussian processes necessarily a GP?
2. Why draw correlated hidden values for nearby inputs?
3. Sample two correlated hidden coordinates and pass them through a linear and a radial outer kernel. Compare an average kernel with the kernel at the mean.

[Open the problem set](../notebooks/18_deep_gp.ipynb) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md) · [Sparse Gaussian Processes · FITC and VFE](../notes/17_sparse_gp.md) · [Convolutional Gaussian Processes](../notes/19_convolutional_gp.md)

Further reading · [DGP](https://proceedings.mlr.press/v31/damianou13a.html) · [VFE](https://proceedings.mlr.press/v5/titsias09a.html)

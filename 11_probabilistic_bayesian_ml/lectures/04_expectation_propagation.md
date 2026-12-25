# 11.1d · Expectation Propagation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_expectation_propagation.md) · [Lecture](../lectures/04_expectation_propagation.md) · [Notebook](../notebooks/04_expectation_propagation.ipynb)

**Syllabus coverage.** Expectation Propagation (EP)

## 1. Can a difficult likelihood be approximated one observation at a time?

Expectation propagation (EP) replaces difficult factors by tractable sites. To refine a site, remove its old contribution, insert the true factor temporarily and match the moments of that local distribution. This is useful for Gaussian models with non-Gaussian observations.

![Expectation Propagation · The cavity already contains all other sites. Removing the old site first prevents double counting. The new approximation matches the tilted mean and variance.](../diagrams/04_expectation_propagation.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $p_0$ | Gaussian prior |
| $f_i,\tilde f_i$ | true factor and approximate site |
| $q$ | global Gaussian approximation |
| $q_{\setminus i}$ | cavity without site i |
| $\Lambda,h$ | precision and precision times mean |
| $\eta$ | damping fraction |

$$
q\propto p_0\prod_i\tilde f_i,\qquad q_{\setminus i}\propto q/\tilde f_i,\qquad \hat p_i=\frac{f_iq_{\setminus i}}{\int f_i(z)q_{\setminus i}(z)\,dz}\tag{1}
$$

Project the tilted density $\hat p_i$ onto a Gaussian by minimizing $\mathrm{KL}(\hat p_i\|q_{\rm new})$. Taking derivatives of the expected Gaussian log density matches its mean m and covariance S. Gaussian products add natural parameters, so division subtracts them.

$$
\Lambda_i^*=S^{-1}-\Lambda_{\setminus i},\quad h_i^*=S^{-1}m-h_{\setminus i},\qquad (\Lambda_i,h_i)\leftarrow(1-\eta)(\Lambda_i,h_i)+\eta(\Lambda_i^*,h_i^*)\tag{2}
$$

Cycle through sites, rebuilding the global approximation from the updated natural parameters. Check that the cavity and global precision remain positive definite. Individual sites can be unnormalized. If moments oscillate, reduce $\eta$ to give each proposed update less weight.

## 3. A worked example

Multiply **Global precision** by **Global mean**. Predict the shape of **Natural vector** and compute its top-left entry.

![Global precision times Global mean gives Natural vector](../diagrams/matrix/04_expectation_propagation.svg)

$$
\begin{bmatrix}3&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}5\\5\end{bmatrix}\tag{3}
$$

The first entry is $(3)(1) + (1)(2)=5$. The natural vector is (5,5). Removing a site with identity precision and vector (1,0) gives cavity precision with rows (2,1) and (1,1) and vector (4,5). Solving gives cavity mean (-1,6).

### How does one threshold observation change a standard normal?

Use $f(z)=\mathbf1[z>0]$. The cavity is standard normal, so normalization divides by one half. Symmetry preserves the second raw moment.

$$
E[z\mid z>0]=\sqrt{2/\pi},\qquad \operatorname{Var}(z\mid z>0)=1-2/\pi\tag{4}
$$

The matched Gaussian has mean about 0.798 and variance 0.363. It still assigns some probability below zero, illustrating the limits of matching only two moments.

## 4. Is the tilted distribution the true full posterior?

Only when the other sites are exact up to constants. Usually one factor is exact and the rest are approximations.

### How does EP differ from mean-field variational inference?

EP locally matches moments using a tilted-to-approximation divergence. Mean-field VI minimizes the opposite orientation globally within a product family.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Damping fraction | new-site contribution | slow convergence | unstable oscillations |

**Strength.** Moment matching can represent broader marginals than a factorized fit.

**Assumptions and limitations.** Tilted moments must exist and may require quadrature. General convergence is not guaranteed.

**Time and space.** A dense d-dimensional refactorization costs $O(d^3)$ time and $O(d^2)$ space. Rank-one site changes can cost $O(d^2)$.

## 6. Experiment

Compute tilted moments by quadrature for a positive threshold. Recover the fitted Gaussian by updating a single site's natural parameters.

<details>
<summary>Worked solution</summary>

Check the analytic half-normal moments and observe the fitted Gaussian's negative tail.

</details>

## 7. Problem set

1. Is the tilted distribution the true full posterior?
2. How does EP differ from mean-field variational inference?
3. Compute tilted moments by quadrature for a positive threshold. Recover the fitted Gaussian by updating a single site's natural parameters.

[Open the problem set](../notebooks/04_expectation_propagation.ipynb) · [Variational Inference · ELBO, Mean Field and Structure](../notes/03_variational_inference.md) · [Laplace Approximation](../notes/07_laplace.md) · [Gaussian Process Classification](../notes/16_gp_classification.md)

Further reading · [EP](https://arxiv.org/abs/1301.2294) · [GPML](https://gaussianprocess.org/gpml/chapters/)

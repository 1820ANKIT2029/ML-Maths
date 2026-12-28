# 11.3c · Sparse Gaussian Processes · FITC and VFE

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/17_sparse_gp.md) · [Lecture](../lectures/17_sparse_gp.md) · [Notebook](../notebooks/17_sparse_gp.ipynb)

**Syllabus coverage.** Sparse GPs (FITC, VFE)

## 1. How can a GP use thousands of data points without factoring their full covariance?

Sparse Gaussian processes use a smaller set of inducing variables to summarize the function. Imagine recording a smooth curve at strategically placed landmarks. The two approximations here differ in how they account for what the landmarks fail to capture.

![Sparse Gaussian Processes · FITC and VFE · The low-rank component passes information through a small set of inducing values. Exact kernel covariances can connect every input to every inducing point.](../diagrams/17_sparse_gp.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Whitened features** by **Transpose**. Predict the shape of **Projected covariance** and compute its top-left entry.

![Whitened features times Transpose gives Projected covariance](../diagrams/matrix/17_sparse_gp.svg)

$$
\begin{bmatrix}1\\1/2\\0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1/2&0\end{bmatrix}=\begin{bmatrix}1&1/2&0\\1/2&1/4&0\\0&0&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1)=1$. For training kernel diagonal (1,1,1), the unexplained diagonal is (0,0.75,1). With noise variance 0.5 the trace penalty is 1.75. The last point is poorly covered by the inducing feature.

### Where does the trace term come from?

Write the conditional latent vector as $f=\mu_u+\delta$ with zero-mean residual of covariance R. Expand the squared error and average over the residual.

$$
E[\|y-f\|^2\mid u]=\|y-\mu_u\|^2+\operatorname{tr}(R)\tag{4}
$$

The cross term disappears. Gaussian log likelihood divides the expected squared error by twice the noise variance, which gives the stated penalty.

## 4. Is the FITC log likelihood a lower bound on the exact evidence?

It is the evidence of an altered covariance model. The variational bound has the lower-bound guarantee for the original Gaussian model.

### When does this approximation recover the full covariance?

For $Z=X$ and invertible training kernel, Q equals K. The residual and trace penalty vanish.

### Why the remaining term is a Gaussian log density

Let $A=K_{XZ}K_{ZZ}^{-1}$, with $K_{ZZ}\succ0$ and $\sigma^2>0$. Set $q(f,u)=p(f\mid u)q(u)$. In the ELBO the conditional cancels. After the trace calculation above, the terms depending on $q(u)$ are
$$
E_{q(u)}[\log p(u)+\log\mathcal N(y;Au,\sigma^2I)-\log q(u)].
$$
Normalize the product inside the first two logs to a density $r(u)$ with normalizer $Z$. This expression equals $\log Z-\mathrm{KL}(q\|r)$ and is maximized at $q=r$, which is Gaussian by completing the square. Integrating the linear Gaussian model gives $Z=\mathcal N(y;0,AK_{ZZ}A^\top+\sigma^2 I)$. Since $AK_{ZZ}A^\top=Q$, subtracting the trace penalty gives the bound.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Inducing count | rank budget | large residual trace | approaches exact cost |

**Strength.** Can reduce computation while learning inducing locations.

**Assumptions and limitations.** Poor placements can hide sharp local variation. FITC can treat approximation error like input-dependent noise.

**Time and space.** For $m\ll n$ dense low-rank training costs $O(nm^2+m^3)$ time and $O(nm+m^2)$ storage. One predictive variance typically costs $O(m^2)$.

## 6. Experiment

Use nested inducing sets and compare FITC evidence, the VFE bound and exact evidence. Form dense matrices only for this small reference computation.

<details>
<summary>Worked solution</summary>

The VFE value should stay below exact evidence within numerical tolerance. Inspect the trace as landmarks are added.

</details>

## 7. Problem set

1. Is the FITC log likelihood a lower bound on the exact evidence?
2. When does this approximation recover the full covariance?
3. Use nested inducing sets and compare FITC evidence, the VFE bound and exact evidence. Form dense matrices only for this small reference computation.

[Open the problem set](../notebooks/17_sparse_gp.ipynb) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md) · [Deep Gaussian Processes](../notes/18_deep_gp.md)

Further reading · [VFE](https://proceedings.mlr.press/v5/titsias09a.html) · [FITC](https://jmlr.org/papers/v6/quinonero-candela05a.html)

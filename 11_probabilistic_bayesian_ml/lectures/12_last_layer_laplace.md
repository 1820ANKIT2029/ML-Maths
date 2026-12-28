# 11.2e · Last-Layer Laplace

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/12_last_layer_laplace.md) · [Lecture](../lectures/12_last_layer_laplace.md) · [Notebook](../notebooks/12_last_layer_laplace.ipynb)

**Syllabus coverage.** Last-Layer Laplace

## 1. Can we quantify weight uncertainty without fitting a distribution over an entire neural network?

Freeze a trained feature extractor and make only its last linear map uncertain. The last layer is small enough to inspect its curvature. The method can estimate uncertainty along weakly observed feature directions while retaining a single learned representation.

![Last-Layer Laplace · All samples share one feature vector. Posterior draws vary the output coefficients. Uncertainty about the feature extractor is omitted.](../diagrams/12_last_layer_laplace.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $\Phi$ | n by d frozen feature matrix |
| $w$ | output coefficients with Gaussian prior precision lambda |
| $\lambda$ | positive isotropic prior precision |
| $y$ | binary target vector |
| $p$ | fitted class probabilities |
| $R$ | diagonal likelihood curvature |
| $\phi_*$ | new d-dimensional feature column |

$$
p=\sigma(\Phi w),\quad \nabla F=\Phi^\top(p-y)+\lambda w,\qquad H=\Phi^\top R\Phi+\lambda I,\quad R_{ii}=p_i(1-p_i)\tag{1}
$$

F is binary negative log likelihood plus $\lambda\|w\|^2/2$. The derivative of the sigmoid supplies the entries of R. Solve $H\Delta=-\nabla F$ for a Newton update, using a line search when needed. At the fitted mode $\hat w$, freeze H and approximate the posterior by $\mathcal N(\hat w,H^{-1})$.

$$
z_*=\phi_*^\top w,\qquad z_*\sim\mathcal N(\phi_*^\top\hat w,\phi_*^\top H^{-1}\phi_*),\quad P(y_*=1\mid D)\approx E[\sigma(z_*)]\tag{2}
$$

Average the sigmoid over Gaussian logit samples or use quadrature. For linear Gaussian regression with fixed noise, replace R by inverse noise variance times identity. The last-layer Gaussian posterior is then exact conditional on the features.

## 3. A worked example

Multiply **Covariance** by **Query columns**. Predict the shape of **Covariance times queries** and compute its top-left entry.

![Covariance times Query columns gives Covariance times queries](../diagrams/matrix/12_last_layer_laplace.svg)

$$
\begin{bmatrix}1/4&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&2\end{bmatrix}=\begin{bmatrix}1/4&0\\0&2\end{bmatrix}\tag{3}
$$

The first entry is $(1/4)(1) + (0)(0)=1/4$. The feature columns are (1,0) and (0,2). Dot each with its transformed column to get logit variances 0.25 and four. Both covariance and feature magnitude affect the result.

### What if the training matrix never varies along a direction?

Let u be a unit vector satisfying $\Phi u=0$. Multiply the Hessian by u and invert its eigenvalue.

$$
Hu=\lambda u,\qquad u^\top H^{-1}u=1/\lambda\tag{4}
$$

That direction retains its prior variance. The data cannot constrain a coefficient combination that leaves every training logit unchanged.

## 4. Why can very confident examples contribute little local curvature?

The product $p(1-p)$ tends to zero near either probability boundary. It reaches one quarter at one half.

### Why can an out-of-distribution point still look certain?

A feature extractor may map it near well-observed feature vectors. A last-layer approximation cannot detect that representation failure.

### Why the curvature is invertible

For a Gaussian prior with precision $\lambda I$, $\lambda>0$, the negative log posterior up to constants is
$$
F(w)=\sum_i[\log(1+e^{z_i})-y_i z_i]+\lambda w^\top w/2,\qquad z_i=\phi_i^\top w.
$$
The derivative of each bracket in $z_i$ is $p_i-y_i$. Differentiating again yields $p_i(1-p_i)$. Applying the linear map twice yields the displayed Hessian. For every nonzero $u$, $u^\top H u=\sum_i p_i(1-p_i)(\phi_i^\top u)^2+\lambda\|u\|^2>0$. At zero precision the inverse and the claimed prior variance may both fail to exist.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Prior precision | regularization of classifier weights | unstable separation | predictions close to prior |

**Strength.** The small Hessian supports direct linear algebra.

**Assumptions and limitations.** Errors shared by the feature map remain invisible. Estimate features and curvature only on training data.

**Time and space.** With extracted features, dense curvature costs $O(nd^2)$ work and $O(d^2)$ storage. One factorization costs $O(d^3)$ and each variance solve $O(d^2)$.

## 6. Experiment

Fit a two-feature logistic head with damped prior curvature. Compare plug-in probabilities with averages over posterior draws.

<details>
<summary>Worked solution</summary>

At the zero logit a symmetric posterior gives probability one half. Away from zero inspect where integration softens predictions.

</details>

## 7. Problem set

1. Why can very confident examples contribute little local curvature?
2. Why can an out-of-distribution point still look certain?
3. Fit a two-feature logistic head with damped prior curvature. Compare plug-in probabilities with averages over posterior draws.

[Open the problem set](../notebooks/12_last_layer_laplace.ipynb) · [Laplace Approximation](../notes/07_laplace.md) · [Bayesian Neural Networks](../notes/08_bayesian_neural_networks.md) · [Gaussian Process Regression and Kriging](../notes/15_gp_regression.md)

Further reading · [Laplace](https://arxiv.org/abs/2106.14806)

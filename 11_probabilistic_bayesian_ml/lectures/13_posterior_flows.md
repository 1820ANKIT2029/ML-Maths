# 11.2f · Normalizing Flows as Variational Posteriors

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/13_posterior_flows.md) · [Lecture](../lectures/13_posterior_flows.md) · [Notebook](../notebooks/13_posterior_flows.ipynb)

**Syllabus coverage.** Normalizing Flows as posteriors

## 1. How do we fit a curved posterior while retaining a computable density?

A normalizing flow starts with a simple random vector and applies invertible transformations. Think of stretching a sheet marked with equal-probability cells. Larger cells have lower density because their probability mass stays fixed.

![Normalizing Flows as Variational Posteriors · If each stage expands area by two and three, a small region grows sixfold. Its density becomes one sixth of the original density.](../diagrams/13_posterior_flows.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $z_0,q_0$ | base vector and density |
| $f_k$ | differentiable bijection with a differentiable inverse (up to null sets) |
| $J_k$ | Jacobian evaluated at the layer input |
| $K$ | number of transforms |
| $s,t$ | log-scale and shift functions |
| $x$ | observations |

$$
z_k=f_k(z_{k-1}),\quad \log q_K(z_K)=\log q_0(z_0)-\sum_{k=1}^K\log|\det J_k|\tag{1}
$$

Probability conservation gives $q_k(z_k)dz_k=q_{k-1}(z_{k-1})dz_{k-1}$ in volume notation. For affine coupling, split the input into a and b. Leave a fixed and set $b'=b\odot\exp(s(a))+t(a)$. Its block-triangular Jacobian makes the determinant cheap.

$$
J=\begin{bmatrix}I&0\\\partial b'/\partial a&\operatorname{diag}(e^{s(a)})\end{bmatrix},\qquad \mathcal L=E_{q_0}\left[\log p(x,z_K)-\log q_0(z_0)+\sum_k\log|\det J_k|\right]\tag{2}
$$

The determinant is the product of the diagonal entries, so this layer contributes the sum of log scales. Alternate the unchanged partition between layers. Backpropagate through base samples and transformations to maximize the bound. The density correction has a positive sign inside the ELBO.

## 3. A worked example

Multiply **Linear Jacobian** by **Basis vectors**. Predict the shape of **Mapped basis** and compute its top-left entry.

![Linear Jacobian times Basis vectors gives Mapped basis](../diagrams/matrix/13_posterior_flows.svg)

$$
\begin{bmatrix}1&0\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}1&0\\1&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. The unit square maps to a parallelogram of area two. A density of 0.4 becomes 0.2 at the corresponding output. The shear affects shape without changing this determinant.

### How can zero correlation hide dependence?

Take independent standard normals a and b. Transform to $u=a$ and $v=b+a^2-1$. The Jacobian diagonal is one.

$$
E[v\mid u]=u^2-1,\qquad \operatorname{Cov}(u,v)=E[a^3-a]+E[ab]=0\tag{4}
$$

The conditional mean is curved despite zero covariance. A single Gaussian matching these moments would miss the dependence.

## 4. Why use the absolute determinant?

A reflection reverses orientation but preserves positive volume. A negative density would be invalid.

### What is the inverse of the affine coupling layer?

Keep a. Subtract the predicted shift from the output and multiply by $\exp(-s(a))$. Neither conditioner needs to be invertible.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Flow depth | shape flexibility | residual dependence missed | optimization and memory cost |

**Strength.** Captures skewness and nonlinear dependence with tractable density evaluation.

**Assumptions and limitations.** Every map must be invertible on its domain. Extreme scales can cause numerical instability.

**Time and space.** For d coordinates, K coupling log determinants cost $O(Kd)$ beyond conditioner networks. Training stores intermediate activations.

## 6. Experiment

Transform a Gaussian sample into a curved distribution with a nonconstant scale. Invert it and compare the analytic log determinant with a finite difference.

<details>
<summary>Worked solution</summary>

The recovered samples should agree to numerical precision. The cloud should bend near its center.

</details>

## 7. Problem set

1. Why use the absolute determinant?
2. What is the inverse of the affine coupling layer?
3. Transform a Gaussian sample into a curved distribution with a nonconstant scale. Invert it and compare the analytic log determinant with a finite difference.

[Open the problem set](../notebooks/13_posterior_flows.ipynb) · [Variational Inference · ELBO, Mean Field and Structure](../notes/03_variational_inference.md) · [Bayesian Neural Networks](../notes/08_bayesian_neural_networks.md)

Further reading · [Flows](https://arxiv.org/abs/1505.05770) · [VI](https://arxiv.org/abs/1601.00670)

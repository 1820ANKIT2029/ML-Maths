# 11.2f · Normalizing Flows as Variational Posteriors

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/13_posterior_flows.md) · [Lecture](../lectures/13_posterior_flows.md) · [Notebook](../notebooks/13_posterior_flows.ipynb)

### 1. The Big Picture (What & Why)

**How do we fit a curved posterior while retaining a computable density?**

A normalizing flow starts with a simple random vector and applies invertible transformations. Think of stretching a sheet marked with equal-probability cells. Larger cells have lower density because their probability mass stays fixed.

### 2. How It Works (Intuition & Algorithm)

~~~text
Sample a base vector
      |
      v
Transform it and track log volume changes
      |
      v
Optimize the ELBO using the transformed density
~~~

### 3. Visual / Diagram

![Normalizing Flows as Variational Posteriors · If each stage expands area by two and three, a small region grows sixfold. Its density becomes one sixth of the original density.](../diagrams/13_posterior_flows.svg)

If each stage expands area by two and three, a small region grows sixfold. Its density becomes one sixth of the original density.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Linear Jacobian** by **Basis vectors**. Predict the shape of **Mapped basis** and compute its top-left entry.

![Linear Jacobian times Basis vectors gives Mapped basis](../diagrams/matrix/13_posterior_flows.svg)

$$
\begin{bmatrix}1&0\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}1&0\\1&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. The unit square maps to a parallelogram of area two. A density of 0.4 becomes 0.2 at the corresponding output. The shear affects shape without changing this determinant.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Flow depth | shape flexibility | residual dependence missed | optimization and memory cost |

**Strength.** Captures skewness and nonlinear dependence with tractable density evaluation.

**Assumptions and limitations.** Every map must be invertible on its domain. Extreme scales can cause numerical instability.

**Time and space.** For d coordinates, K coupling log determinants cost $O(Kd)$ beyond conditioner networks. Training stores intermediate activations.

### 6. Practical Checks & Companion Notebook

**Experiment.** Transform a Gaussian sample into a curved distribution with a nonconstant scale. Invert it and compare the analytic log determinant with a finite difference.

**Sanity check.** The recovered samples should agree to numerical precision. The cloud should bend near its center.

[Open the problem set](../notebooks/13_posterior_flows.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why use the absolute determinant?**

<details>
<summary>Worked solution</summary>

A reflection reverses orientation but preserves positive volume. A negative density would be invalid.

</details>

**Related topics.** [Variational Inference · ELBO, Mean Field and Structure](../notes/03_variational_inference.md) · [Bayesian Neural Networks](../notes/08_bayesian_neural_networks.md)

Further reading · [Flows](https://arxiv.org/abs/1505.05770) · [VI](https://arxiv.org/abs/1601.00670)

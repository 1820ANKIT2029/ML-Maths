# 04.4.d · Normalizing Flows

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/36_normalizing_flows.ipynb)

## 1. How can a curved distribution still have a tractable density?

A pair of sensors has a nonlinear trend and a spread that grows with the first reading. Subtracting the trend straightens the data. Rescaling the spread changes the volume assigned to each observation.

A normalizing flow transforms simple random noise through an invertible map.

```text
data x -- f and log volume --> latent z
       <-- inverse f --------- base noise
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $f$ | Invertible map from $x$ to $z$ |
| $p_0$ | Base density, usually standard normal |
| $J_f$ | Jacobian $d\times d$ with entries $\partial f_i/\partial x_j$ |
| $s_1,s_2$ | Positive noise scales |

$$
p_X(x)=p_0(f(x))|\det J_f(x)|\qquad\tag{1}
$$

In the two-dimensional example $\mu$ is the mean of the first coordinate. The function $g$ is the conditional mean of the second given the first. To sample, draw $z$ from the base, compute $x_1=\mu+s_1z_1$ and then $x_2=g(x_1)+s_2z_2$.

$$
L=-\sum_i[\log p_0(f(x_i))+\log|\det J_f(x_i)|]\qquad\tag{2}
$$

Conservation of probability gives $p_X(x)dx=p_0(z)dz$ and $dz=|\det J_f|dx$. For $z_1=(x_1-\mu)/s_1$ and $z_2=(x_2-g(x_1))/s_2$, the Jacobian rows are $(1/s_1,0)$ and $(-g'(x_1)/s_2,1/s_2)$. Its log absolute determinant is $-\log s_1-\log s_2$. With independent standard normal base coordinates, each residual vector $e$ (first coordinate minus $\mu$, or second minus $g$) contributes $n\log s+\sum_i e_i^2/(2s^2)$ to the negative log likelihood up to a constant. At fixed scales this yields the sample mean and polynomial least squares. The scale derivative $(ns^2-\sum_i e_i^2)/s^3$ changes from negative to positive at the root mean square residual if the residual sum of squares is positive. A positive scale floor prevents collapse on an exact fit.

## 3. A triangular transformation and its inverse

Set $z_1=x_1$ and $z_2=(x_2-m(x_1))e^{-s(x_1)}$, where $m$ is a location function and $s$ a log scale. By the product rule $a=\partial z_2/\partial x_1=-m'(x_1)e^{-s(x_1)}-s'(x_1)z_2$. Then

$$
J_f=\begin{bmatrix}1&0\\a&e^{-s(x_1)}\end{bmatrix},\quad \log|\det J_f|=-s(x_1).\qquad\tag{3}
$$

The inverse first recovers $x_1=z_1$ and then $x_2=m(z_1)+e^{s(z_1)}z_2$. The trend can bend arbitrarily without affecting the determinant. Only the scale changes local area.

## 4. A worked example

![Jacobian multiplied by Small change gives Mapped change.](../diagrams/36_normalizing_flows.svg)

Find entry $(1,1)$ of **Mapped change**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1/2&0\\-1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}1\\0\end{bmatrix}\qquad\tag{4}
$$

This triangular Jacobian sends the input direction $(2,1)$ to $(1,0)$. The determinant is $0.5(2)-0=1$. Local area is preserved even though directions change.

## 5. Algorithm and assumptions

1. Choose an invertible map from data to noise.
2. Track its local volume change.
3. Maximize likelihood and reverse the map for sampling.

**When to use it.** Continuous density modeling with both sampling and exact density evaluation. Transformation is one-to-one with nonzero determinant. The lab assumes constant conditional variance.

**A point to watch.** Using the inverse Jacobian with the forward sign reverses the volume correction.

## 6. Experimental design

**Preprocessing Required:** Use common measurement units and finite inputs. A density changes with units, so compare models on the same scale.

**Evaluation design:** Fit each candidate density on training folds. Compare $\frac1m\sum_{i=1}^m\log p(x_i)$ on $m$ excluded rows. Larger values mean more predictive probability density.

**Sanity Check:** Check forward-inverse round trips and held-out log density.

**Question for the experiment.** Which polynomial degree improves held-out log density? Consider whether increasing degree can compensate for a wrong noise model.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Polynomial degree | Conditional flexibility | Misses curves | Wavy overfit |
| Scale floor | Smallest noise | Unstable density | Blurs detail |

**Strengths (Pros):**

- Exact density
- Reversible sampling

**Weaknesses (Cons):**

- Invertibility constraints
- Limited simple maps

**Time & Space Complexity:** With $p$ polynomial columns, this two-dimensional fit costs $O(np^2+p^3)$ time and $O(np)$ space. Density and inversion cost $O(p)$ per row.

</details>

## 7. Problems

1. If the forward Jacobian determinant is 2, what is the data density relative to the base density at the mapped point?
2. Derive the inverse and log determinant of a two-coordinate location-scale transformation.
3. Use a quadratic trend and log scale equal to the first coordinate. Verify a round trip and the Jacobian determinant.

<details>
<summary>Solution to problem 1</summary>

It is twice the base density. A small data region maps to twice the volume.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/36_normalizing_flows.ipynb) · [Gaussian Mixture Density](35_gaussian_mixture.md) · [Parzen Windows](34_parzen_windows.md)

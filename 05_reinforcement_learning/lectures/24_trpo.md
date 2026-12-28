# 05.3d · Trust Region Policy Optimization (TRPO)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/24_trpo.md) · [Full lecture](../lectures/24_trpo.md) · [Problem set](../notebooks/24_trpo.ipynb)

## 1. How far should a policy move in a direction that improves reward?

A small change in one policy parameter can move probabilities much more than the same change in another. A common Euclidean step ignores that difference.

Trust region policy optimization seeks a better policy while limiting average change in action distributions. The local geometry of probability distributions gives a scale for a policy step.

![surrogate gradient → Fisher solve → scale step → backtrack](../diagrams/24_trpo.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $g$ | surrogate gradient column |
| $F$ | local KL Hessian or Fisher matrix |
| $s$ | parameter step |
| $\delta$ | positive KL budget |

$$
\bar D_{\rm KL}(\pi_{\rm old}\Vert\pi_{\theta+s})\approx\tfrac12s^\top Fs\tag{1}
$$

$$
\max_s g^\top s\quad\text{subject to}\quad s^\top Fs/2\le\delta\tag{2}
$$

The average divergence over old-policy states has zero first derivative at the old policy. Its second-order expansion gives the ellipsoid. For positive definite $F$ and nonzero $g$, an interior step could move slightly along $g$ to improve, so the constraint is active. Differentiating $g^\top s-\lambda(s^\top Fs/2-\delta)$ gives $g=\lambda Fs$ with $\lambda>0$. Substitution yields $\lambda^2=g^\top F^{-1}g/(2\delta)$, hence

$$
s=\sqrt{\frac{2\delta}{g^\top F^{-1}g}}F^{-1}g.\tag{3}
$$

Use conjugate gradients with matrix-vector products in large networks. Damping improves conditioning. A line search checks the actual surrogate and measured KL because Taylor expansions are local.

## 3. A worked example

Find entry $(1,1)$ of **Direction** by pairing the first row of **Inverse Fisher** with the first column of **Gradient**. Predict the output shape first.

![Inverse Fisher times Gradient gives Direction.](../diagrams/matrix/24_trpo.svg)

$$
\begin{bmatrix}1&0\\0&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}1\\1/2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1) + (0)(2)=1$. The direction is $(1,.5)$ and the quadratic form is 2. With budget .01 the final step is $(.1,.05)$.

## 4. Does a local quadratic budget bound the exact KL for every step?

Only to second order. For a Bernoulli policy with probability $p$, the logit curvature is $p(1-p)$. Let $D(t)$ denote KL after a logit increase $t$ and $q(t)$ the new probability. Differentiating the Bernoulli KL gives $D'(t)=q(t)-p$ and $D''(t)=q(t)(1-q(t))$. As a negative logit moves toward zero, curvature grows. Thus $D(h)=\int_0^h(h-t)D''(t)\,dt>h^2p(1-p)/2$ for a positive step ending at or before zero.

### Why is the score covariance a curvature matrix?

Write $s=\nabla\log\pi_\theta(a)$ at a fixed state. For a smooth positive policy on a finite support, differentiate $\sum_a\pi_\theta(a)=1$ twice. Substituting $\nabla\pi=\pi s$ gives

$$
0=E[ss^\top+\nabla^2\log\pi_\theta(a)],\qquad F=E[ss^\top].\tag{5}
$$

The Hessian of forward KL at the old parameters is the negative expected log Hessian, hence $F$. Since $u^\top Fu=E[(s^\top u)^2]$, it is positive semidefinite. Redundant parameters may require damping.

## 5. From the equations to a decision

1. Estimate the gradient and mean policy divergence on a rollout.
2. Solve for a curvature-adjusted direction.
3. Backtrack until measured divergence and surrogate improvement pass.

**Conditions.** Use common support and sufficient data to estimate the local metric.

**Failure mode.** A measured average KL can hide large changes at infrequent states.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| KL budget | allowed movement | slow training | poor approximation |
| Damping | conditioning | unstable solve | weak curvature correction |

**Strengths**

- Distribution-aware direction
- Explicit acceptance test

**Weaknesses**

- Repeated passes
- Curvature noise

**Time and space.** For $p$ parameters a dense solve costs $O(p^3)$ time and $O(p^2)$ space. Iterative solves need one batch product per iteration. Acting uses one network.

## 6. Experiment

Use a one-logit Bernoulli policy. Compare exact KL and the quadratic prediction over budgets, then backtrack using the exact divergence.

<details>
<summary>Interpret the comparison</summary>

The positive step improves expected reward when success is rewarded. Check the accepted step against each budget.

</details>

## 7. Problem set

1. Does a local quadratic budget bound the exact KL for every step?
2. Find entry $(1,1)$ of **Direction** by pairing the first row of **Inverse Fisher** with the first column of **Gradient**. Predict the output shape first.
3. Use a one-logit Bernoulli policy. Compare exact KL and the quadratic prediction over budgets, then backtrack using the exact divergence.
4. Why is the score covariance a curvature matrix? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/24_trpo.ipynb) · [Proximal Policy Optimization (PPO)](../notes/23_ppo.md) · [Soft Actor-Critic (SAC)](../notes/25_sac.md)

Further reading · [Research paper](https://arxiv.org/abs/1502.05477)

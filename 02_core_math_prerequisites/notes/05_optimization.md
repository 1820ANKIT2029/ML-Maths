# 02.05 · Optimization, constraints and sparsity

[Module 02](../README.md) · [Notebook](../notebooks/05_optimization.ipynb) · [Revision](../REVISION.md)

**How do you know a trained model has reached a minimum?** An optimizer proposes weights. A mathematical check can show whether another feasible choice could improve the objective. We will use three kinds of evidence, a gradient, a constraint multiplier and a subgradient.

## When a zero gradient settles the question

A set $C$ is convex if the line segment between any two of its points lies in $C$. A function $f$ on a convex domain is convex if for $0\le t\le1$,

$$
f((1-t)x+ty)\le(1-t)f(x)+tf(y).
$$

Assume $f$ is differentiable on an open convex domain. Subtract $f(x)$, divide by $t>0$ and take $t\downarrow0$. The left side becomes the directional derivative toward $y$.

$$
\nabla f(x)^\top(y-x)\le f(y)-f(x).
$$

This **supporting-plane inequality** proves that a stationary point of a differentiable convex function is a global minimum. Strict convexity makes an existing minimum unique, since the midpoint of two distinct minimizers would have still lower loss. Existence needs a separate argument. For example, $e^{-x}$ is strictly convex and has no finite minimizer on $\mathbb R$.

For twice continuously differentiable functions, restricting to a line $g(t)=f(x+td)$ gives $g''(t)=d^\top\nabla^2f(x+td)d$. A positive semidefinite Hessian everywhere on the domain implies $g''\ge0$, so $g'$ is nondecreasing. Take $d=y-x$ and $0<t<1$. The average derivative on $[0,t]$ cannot exceed its average on $[t,1]$. Hence

$$
\frac{g(t)-g(0)}{t}\le\frac{g(1)-g(t)}{1-t}.
$$

Rearranging gives $g(t)\le(1-t)g(0)+tg(1)$, exactly the convexity inequality. The endpoints give equality.

A zero gradient alone is inconclusive without such information. From the origin, $u^2-v^2$ increases along the $u$ axis and decreases along the $v$ axis.

## A quadratic with two different curvatures

Suppose two model coefficients have preferred values 2 and 1. Deviating from the second target costs twice as much at the same displacement. Let $x=(u,v)^\top$ and minimize

$$
f(u,v)=\frac12\big[(u-2)^2+2(v-1)^2\big].
$$

Direct differentiation gives

$$
\nabla f=\begin{bmatrix}u-2\\2(v-1)\end{bmatrix},\qquad
H=\begin{bmatrix}1&0\\0&2\end{bmatrix}.
$$

The minimum is $x^\star=(2,1)^\top$, with value zero. The Hessian is positive definite, so this minimizer is unique.

### Which learning rates work?

For gradient descent $x_{t+1}=x_t-\eta\nabla f(x_t)$, subtract $x^\star$ and use $\nabla f(x)=H(x-x^\star)$. The errors evolve independently.

$$
u_{t+1}-2=(1-\eta)(u_t-2),\qquad
v_{t+1}-1=(1-2\eta)(v_t-1).
$$

Both errors converge to zero from every starting point precisely when $|1-\eta|<1$ and $|1-2\eta|<1$, hence $0<\eta<1$.

| Step from $(0,0)$ | $\eta=0.5$ | $\eta=1$ |
|---|---|---|
| 1 | $(1,1)$ | $(2,2)$ |
| 2 | $(1.5,1)$ | $(2,0)$ |
| 3 | $(1.75,1)$ | $(2,2)$ |

At $\eta=1$ the loss stays at 1 after the first step, yet the second coefficient oscillates forever. Inspect both the gradient norm and the parameter changes before declaring convergence.

For a symmetric positive definite quadratic, the [eigenbasis](02_matrix_decompositions.md) of $H$ gives a multiplier $1-\eta\lambda_j$ in direction $j$. All directions contract for $0<\eta<2/\lambda_{\max}$. This is an exact result for a fixed quadratic. A neural network's curvature can change at each update.

## What if a constraint rules out the unconstrained fit?

Suppose the coefficients must satisfy $u+v\le1$. The unconstrained minimizer has sum three. Since an interior minimum would require zero gradient, the constrained optimum must be on the boundary if it exists.

### First solve the equality problem

On $u+v=1$, any movement along $(1,-1)^\top$ preserves feasibility. At an optimum on the line the derivative along that direction vanishes. The gradient must therefore be parallel to its normal $(1,1)^\top$. Introduce a Lagrange multiplier $\lambda$ and write

$$
\mathcal L(u,v,\lambda)=f(u,v)+\lambda(u+v-1).
$$

For an equality constraint the multiplier is unrestricted. Stationarity in $u$ and $v$ and feasibility give

$$
u-2+\lambda=0,\qquad 2(v-1)+\lambda=0,\qquad u+v=1.
$$

Thus $u=2-\lambda$ and $v=1-\lambda/2$. Substituting into the budget gives $3-3\lambda/2=1$, hence

$$
\lambda=\frac43,\qquad u=\frac23,\qquad v=\frac13,\qquad
f(u,v)=\frac12\left(\frac{16}{9}+\frac89\right)=\frac43.
$$

### Check the original inequality with KKT conditions

For a differentiable convex objective, differentiable convex inequalities $g_i(x)\le0$ and affine equalities $Ax=b$, define

$$
\mathcal L(x,\lambda,\nu)
=f(x)+\sum_i\lambda_i g_i(x)+\nu^\top(Ax-b).
$$

The Karush–Kuhn–Tucker conditions provide an optimality certificate.

| Condition | General form | Our budget |
|---|---|---|
| Primal feasibility | $g_i(x)\le0,\ Ax=b$ | $2/3+1/3=1$ |
| Dual feasibility | $\lambda_i\ge0$ | $4/3>0$ |
| Complementary slackness | $\lambda_i g_i(x)=0$ | $(4/3)(0)=0$ |
| Stationarity | $\nabla_x\mathcal L=0$ | $(-4/3,-4/3)^\top+(4/3)(1,1)^\top=0$ |

**Why the certificate works.** Fix the multipliers at their candidate values. At any feasible $y$, $\mathcal L(y,\lambda,\nu)\le f(y)$ by the signs of the inequalities. Convexity and stationarity imply $\mathcal L(x,\lambda,\nu)\le\mathcal L(y,\lambda,\nu)$. Feasibility and complementary slackness imply $\mathcal L(x,\lambda,\nu)=f(x)$. Combining gives $f(x)\le f(y)$.

For finite differentiable convex functions on $\mathbb R^d$, an attained minimum and a point satisfying all equalities and strict inequalities ensure that such multipliers exist under Slater's condition. The origin is strictly feasible for our budget. In a nonconvex problem, satisfying the same equations alone need not certify a global minimum.

**Interpretation.** Replace 1 by budget $B$ near 1. Solving again gives $\lambda(B)=2(3-B)/3$ and optimal loss $(3-B)^2/3$. Its derivative at $B=1$ is $-4/3$. The multiplier measures how fast a small relaxation reduces the best attainable loss. At $B>3$ the unconstrained solution is feasible and the multiplier is zero.

## A corner can be optimal

An absolute-value penalty creates a corner at zero. For a convex function $g$, a **subgradient** at $t$ is a slope $s$ satisfying $g(y)\ge g(t)+s(y-t)$ for every $y$. Write $\partial g(t)$ for all such slopes. By definition, $0\in\partial g(t)$ exactly when $t$ is a global minimizer.

For $g(t)=|t|$ at zero, the inequality becomes $|y|\ge sy$. Positive $y$ requires $s\le1$ and negative $y$ requires $s\ge-1$. Thus $\partial g(0)=[-1,1]$. Away from zero the only subgradient is the sign.

Given a proposed vector $c$, solve a penalized update

$$
\min_p\ \frac12\lVert p-c\rVert_2^2+\lambda\lVert p\rVert_1,\qquad\lambda\ge0.
$$

Each coordinate separates. For a coordinate target $c_j$ the optimality condition is $0\in t-c_j+\lambda\partial|t|$. A positive solution requires $t=c_j-\lambda>0$. A negative solution requires $t=c_j+\lambda<0$. At zero the interval $[-c_j-\lambda,-c_j+\lambda]$ must contain zero. Combining these cases gives **soft thresholding**,

$$
p_j=\operatorname{sign}(c_j)\max(|c_j|-\lambda,0).
$$

With $c=(2,-0.25)^\top$ and $\lambda=0.5$, the result is $(1.5,0)^\top$. The first residual $-0.5$ cancels the penalty derivative $+0.5$. The second residual $0.25$ can be canceled by choosing subgradient $-0.5$ inside $[-1,1]$ and multiplying by the penalty weight.

**Check the scaling.** The simple threshold assumes unit quadratic curvature. If the coordinate loss is $at^2/2-ct+\lambda|t|$ with $a>0$, the solution is $\operatorname{sign}(c)\max(|c|-\lambda,0)/a$. For half the mean squared error in [Lasso regression](../../03_supervised_learning/notes/03_lasso_regression.md), both $a$ and $c$ include a factor $1/n$. Changing the normalization of only the data term changes the effective regularization.

A dense $d$-dimensional quadratic gradient with a stored Hessian costs $O(d^2)$ operations. A diagonal Hessian and an elementwise threshold each require only $O(d)$. In large models, apply a gradient or Hessian action directly where possible.

**Applications** · [Support vector machines](../../03_supervised_learning/notes/19_svm.md) · [Ridge regression](../../03_supervised_learning/notes/02_ridge_regression.md) · [Neural network optimizers](../../06_deep_learning/notes/05_optimizers.md)

## Exercises to solve independently

1. Choose a constant step size that minimizes $\max(|1-\eta|,|1-2\eta|)$ for the example. Predict both coordinate errors after five steps and verify them numerically.
2. Keep $u+v\le1$ and add $v\ge0.6$. Find all active constraints, solve for the new coefficients and give the multipliers that certify optimality.
3. Replace the absolute-value penalty in the update with $\lambda\lVert p\rVert_2^2/2$. Derive the solution and compare the two methods as the second coordinate of $c$ varies from $-1$ to $1$. Which one gives an interval of exact zeros?

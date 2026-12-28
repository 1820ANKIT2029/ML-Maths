# 05.4c · Model Predictive Control (MPC)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/31_mpc.md) · [Full lecture](../lectures/31_mpc.md) · [Problem set](../notebooks/31_mpc.ipynb)

## 1. Why solve for ten actions if we will execute only one?

A cart must stop at the origin. A gust of wind changes its position after the first move. Yesterday's sequence is now based on an incorrect starting point.

Model predictive control optimizes a finite sequence, applies its first action and replans after observing the result. Feedback corrects disturbances and lets the planner account for changing constraints.

![measure state → optimize sequence → execute first action → measure again](../diagrams/31_mpc.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $x,u$ | state and action columns |
| $A,B$ | linear dynamics |
| $X,U$ | stacked future states and controls |
| $Q,R$ | state and input costs |
| $H$ | horizon |

$$
x_{t+1}=Ax_t+Bu_t,\quad X=Sx_0+TU\tag{1}
$$

$$
J=X^\top QX+U^\top RU\tag{2}
$$

Unrolling produces block rows $A^i$ in $S$ and blocks $A^{i-j}B$ in $T$ for $1\le j\le i\le H$. Later controls cannot change earlier states, so blocks above the diagonal vanish. Take symmetric $Q\succeq0$ and $R\succ0$. Substituting for $X$ gives a constant plus $2U^\top T^\top QSx_0+U^\top(T^\top QT+R)U$. Setting the gradient in $U$ to zero and dividing by two gives

$$
(T^\top QT+R)U^*=-T^\top QSx_0.\tag{3}
$$

For any nonzero $h$, $(Th)^\top Q(Th)+h^\top Rh>0$, so the Hessian is positive definite and the unconstrained optimum is unique. Linear input and state bounds turn this into a quadratic program. Independently clipping the solution need not solve the constrained problem.

## 3. A worked example

Find entry $(1,1)$ of **Position changes** by pairing the first row of **Cumulative map** with the first column of **Controls**. Predict the output shape first.

![Cumulative map times Controls gives Position changes.](../diagrams/matrix/31_mpc.svg)

$$
\begin{bmatrix}1&0\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\-1/2\end{bmatrix}=\begin{bmatrix}-1\\-3/2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(-1) + (0)(-1/2)=-1$. For $x_{t+1}=x_t+u_t$ starting at 2, changes −1 and −1.5 predict states 1 and .5. The second control cannot affect the first observation.

## 4. How is this related to a linear quadratic regulator?

For one step with cost $(ax+bu)^2+\rho u^2$ and $\rho>0$, the optimal input is $-abx/(b^2+\rho)$. Substituting gives future cost $\rho a^2x^2/(b^2+\rho)$. The quadratic form survives elimination, allowing backward recursion. With uncertain state, linear Gaussian filtering supplies a conditional mean for classical unconstrained LQG.

### What does the two-step optimal plan look like?

Use the scalar integrator from the example, $x_0=2$, and unit costs for positions and inputs. The displayed cumulative map gives $T^\top T+I$ and the linear term directly.

$$
\begin{bmatrix}3&1\\1&2\end{bmatrix}\begin{bmatrix}u_0\\u_1\end{bmatrix}=\begin{bmatrix}-4\\-2\end{bmatrix},\qquad U^*=(-1.2,-.4)^\top.\tag{5}
$$

The predicted states are .8 and .4. Only the first action is applied. If a disturbance changes the next measurement to 1, the same two-step solve now starts at 1 and proposes −.6. Simply taking the old second input would give −.4.

## 5. From the equations to a decision

1. Estimate the current state.
2. Predict future states under candidate controls and minimize cost subject to constraints.
3. Apply only the first input and shift the horizon.

**Conditions.** Use measured states or a calibrated state estimate. Stability may require a terminal cost or constraint.

**Failure mode.** A finite cheap trajectory alone cannot prove indefinite feasibility.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Horizon | lookahead | late reactions | slow solves |
| Input penalty | control effort | abrupt movement | sluggish correction |

**Strengths**

- Replans under disturbances
- Handles explicit bounds

**Weaknesses**

- Needs a model
- Repeated optimization

**Time and space.** With $m$ inputs a dense unconstrained solve takes $O((Hm)^3)$ time and $O((Hm)^2)$ solver memory after forming the system. Replanning repeats this cost.

## 6. Experiment

Compare a fixed open-loop plan with feedback replanning under the same impulse. Use a scalar integrator and quadratic cost.

<details>
<summary>Interpret the comparison</summary>

Both methods share a starting plan. Only the replanning controller sees the displacement when selecting later moves.

</details>

## 7. Problem set

1. How is this related to a linear quadratic regulator?
2. Find entry $(1,1)$ of **Position changes** by pairing the first row of **Cumulative map** with the first column of **Controls**. Predict the output shape first.
3. Compare a fixed open-loop plan with feedback replanning under the same impulse. Use a scalar integrator and quadratic cost.
4. What does the two-step optimal plan look like? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/31_mpc.ipynb) · [World Models](../notes/30_world_models.md) · [Discount Factor (gamma)](../notes/06_discount_factor.md)

Further reading · [CS229, Reinforcement Learning and Control](https://cs229.stanford.edu/notes2020spring/cs229-notes12.pdf)

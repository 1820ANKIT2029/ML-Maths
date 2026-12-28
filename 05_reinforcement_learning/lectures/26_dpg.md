# 05.3f · Deterministic Policy Gradient (DPG)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/26_dpg.md) · [Full lecture](../lectures/26_dpg.md) · [Problem set](../notebooks/26_dpg.ipynb)

## 1. Can a policy improve without computing an action probability?

A controller outputs a continuous valve opening. Its critic predicts how the score changes under a tiny adjustment.

A deterministic policy gradient differentiates a critic through a policy's chosen action. It avoids searching a continuous action grid or requiring a probability density for a deterministic choice.

![state → actor action → critic action slope → chain rule](../diagrams/26_dpg.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $\mu_\theta$ | deterministic actor |
| $J_\mu$ | action by parameter Jacobian |
| $Q^\mu$ | action value |
| $d^\mu$ | normalized discounted state frequencies |
| $\gamma$ | discount in $[0,1)$ |

$$
V^\mu(s)=Q^\mu(s,\mu_\theta(s))\tag{1}
$$

$$
\nabla_\theta J=\frac{1}{1-\gamma}E_{s\sim d^\mu}[J_\mu(s)^\top\nabla_a Q^\mu(s,a)|_{a=\mu_\theta(s)}]\tag{2}
$$

Let $\nu$ be a fixed initial distribution and $J=\nu^\top V^\mu$. Write $Q^\mu(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\mu(s')$. When differentiating $V^\mu(s)$, the action path contributes $g(s)^\top=J_\mu(s)^\top\nabla_a Q^\mu(s,a)$ at the actor action, including the action dependence of the transition law. Holding $a$ fixed leaves the future-policy path $\gamma\sum_{s'}P(s'\mid s,a)\nabla_\theta V^\mu(s')$.

$$
D=g+\gamma P_\mu D,\qquad D=\sum_{t\ge0}\gamma^tP_\mu^t g.\tag{3}
$$

Rows of $D$ and $g$ hold transposed gradients. The omitted remainder after $k$ terms is $\gamma^k P_\mu^k D$, which vanishes for bounded gradients. Left multiplication by $\nu^\top$ gives the discounted visitation row $\sum_{t\ge0}\gamma^t\nu^\top P_\mu^t=(d^\mu)^\top/(1-\gamma)$, since the total mass is $1/(1-\gamma)$. Replay from another policy changes the state weighting.

## 3. A worked example

Find entry $(1,1)$ of **Parameter slope** by pairing the first row of **Jacobian transpose** with the first column of **Action slope**. Predict the output shape first.

![Jacobian transpose times Action slope gives Parameter slope.](../diagrams/matrix/26_dpg.svg)

$$
\begin{bmatrix}1&0\\0&2\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\-1\end{bmatrix}=\begin{bmatrix}3\\-2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(3) + (0)(-1)=3$. The second action changes twice as fast as its parameter. The local parameter gradient is $(3,-2)^\top$.

## 4. Why is a small value error insufficient to guarantee a good actor direction?

An added error $\epsilon\sin(ka)$ changes the critic by at most $\epsilon$ but changes its derivative at zero by $\epsilon k$. Fine ripples can reverse the estimated slope.

### Why is the actor derivative a transpose product?

A small parameter change $h$ changes the proposed action by $J_\mu h$ to first order. The critic change is the dot product of that action change with its action gradient.

$$
\Delta Q\approx(\nabla_a Q)^\top J_\mu h=(J_\mu^\top\nabla_a Q)^\top h.\tag{5}
$$

For $m$ action components and $p$ parameters the Jacobian has shape $m$ by $p$. The transpose maps an action-space direction to a parameter-space direction. Reverse-mode differentiation computes this product without materializing the Jacobian.

## 5. From the equations to a decision

1. Estimate the current policy's critic.
2. Evaluate the action slope at the actor output.
3. Multiply by the actor Jacobian transpose and ascend.

**Conditions.** Assume smooth actions and bounded gradients permitting differentiation through expectations.

**Failure mode.** Evaluate the critic derivative at the current actor action, even if a replay action was different.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Actor rate | ascent step | slow adjustment | overshoot |
| Exploration scale | action coverage | poor slope estimates | irrelevant actions |

**Strengths**

- Direct continuous output
- Efficient deployment

**Weaknesses**

- Sensitive to critic slopes
- Needs exploration

**Time and space.** A batch of $B$ costs $O(BC)$ with per-row forward and backward cost $C$. Store policy and critic weights. Acting uses one actor pass.

## 6. Experiment

Check a two-parameter chain rule against central differences on a quadratic reward. Vary the difference step.

<details>
<summary>Interpret the comparison</summary>

The one-step critic is exact. Tiny steps lose precision through subtraction. The graph uses absolute error on a linear scale.

</details>

## 7. Problem set

1. Why is a small value error insufficient to guarantee a good actor direction?
2. Find entry $(1,1)$ of **Parameter slope** by pairing the first row of **Jacobian transpose** with the first column of **Action slope**. Predict the output shape first.
3. Check a two-parameter chain rule against central differences on a quadratic reward. Vary the difference step.
4. Why is the actor derivative a transpose product? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/26_dpg.ipynb) · [Deep Deterministic Policy Gradient (DDPG)](../notes/27_ddpg.md) · [REINFORCE (Monte Carlo Policy Gradients)](../notes/21_reinforce.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)

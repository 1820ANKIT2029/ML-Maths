# 05.3f · Deterministic Policy Gradient (DPG)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/26_dpg.md) · [Full lecture](../lectures/26_dpg.md) · [Problem set](../notebooks/26_dpg.ipynb)

### 1. The Big Picture (What & Why)

**Can a policy improve without computing an action probability?**

A controller outputs a continuous valve opening. Its critic predicts how the score changes under a tiny adjustment.

- **What is it?** A deterministic policy gradient differentiates a critic through a policy's chosen action.
- **Why use it?** It avoids searching a continuous action grid or requiring a probability density for a deterministic choice.
- **Real-world analogy.** Follow the local slope of a hill to adjust a steering wheel.
- **Best used for.** Smooth continuous control with a differentiable action-value function.

### 2. How It Works (Intuition & Algorithm)

1. Estimate the current policy's critic.
2. Evaluate the action slope at the actor output.
3. Multiply by the actor Jacobian transpose and ascend.

### 3. Visual / Diagram

~~~text
state
   |
   +--> actor action
   |
   +--> critic action slope
   |
   +--> chain rule
~~~

![state → actor action → critic action slope → chain rule](../diagrams/26_dpg.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Parameter slope** by pairing the first row of **Jacobian transpose** with the first column of **Action slope**. Predict the output shape first.

![Jacobian transpose times Action slope gives Parameter slope.](../diagrams/matrix/26_dpg.svg)

$$
\begin{bmatrix}1&0\\0&2\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\-1\end{bmatrix}=\begin{bmatrix}3\\-2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(3) + (0)(-1)=3$. The second action changes twice as fast as its parameter. The local parameter gradient is $(3,-2)^\top$.

**Key assumptions.** Assume smooth actions and bounded gradients permitting differentiation through expectations.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Check a two-parameter chain rule against central differences on a quadratic reward. Vary the difference step.

**Sanity check.** The one-step critic is exact. Tiny steps lose precision through subtraction. The graph uses absolute error on a linear scale.

[Open the problem set](../notebooks/26_dpg.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Evaluate the critic derivative at the current actor action, even if a replay action was different.

**Self-test.** Why is a small value error insufficient to guarantee a good actor direction?

<details>
<summary>Worked solution</summary>

An added error $\epsilon\sin(ka)$ changes the critic by at most $\epsilon$ but changes its derivative at zero by $\epsilon k$. Fine ripples can reverse the estimated slope.

</details>

**Related topics.** [Deep Deterministic Policy Gradient (DDPG)](../notes/27_ddpg.md) · [REINFORCE (Monte Carlo Policy Gradients)](../notes/21_reinforce.md)

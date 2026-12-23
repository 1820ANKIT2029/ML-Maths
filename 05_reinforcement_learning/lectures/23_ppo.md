# 05.3c · Proximal Policy Optimization (PPO)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/23_ppo.md) · [Full lecture](../lectures/23_ppo.md) · [Problem set](../notebooks/23_ppo.ipynb)

## 1. When does a policy update stop receiving extra credit?

A successful action becomes twice as likely after several passes through the same rollout. The original evidence may be too weak to justify further increases.

Proximal policy optimization limits the incentive to move action probabilities far in a favorable direction on a fixed batch. Reusing old samples with an unrestricted surrogate can push a new policy far from its data source.

![freeze old policy → probability ratio → clip favorable gains → refresh rollout](../diagrams/23_ppo.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $\rho_i$ | new over old action probability |
| $A_i$ | fixed advantage estimate |
| $\epsilon$ | clip radius |
| $B$ | batch size |
| $D_\rho$ | diagonal ratio matrix |

$$
\rho_i=\exp(\log\pi_\theta(a_i\mid s_i)-\log\pi_{\rm old}(a_i\mid s_i)),\quad u=D_\rho A\tag{1}
$$

$$
L=B^{-1}\sum_i\min(u_i,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i)\tag{2}
$$

Maximize $L$. For positive advantage the term is $A_i\min(\rho_i,1+\epsilon)$. Multiplying by a negative number reverses the order, so a negative advantage gives $A_i\max(\rho_i,1-\epsilon)$.

Within an unclipped region the derivative is $\rho_i A_i\nabla\log\pi_\theta(a_i\mid s_i)$. A favorable change past the cutoff gives zero derivative for that sample. Unfavorable changes still contribute.

## 3. A worked example

Find entry $(1,1)$ of **Raw terms** by pairing the first row of **Ratios** with the first column of **Advantages**. Predict the output shape first.

![Ratios times Advantages gives Raw terms.](../diagrams/matrix/23_ppo.svg)

$$
\begin{bmatrix}3/2&0\\0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-2\end{bmatrix}=\begin{bmatrix}3\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(3/2)(2) + (0)(-2)=3$. Raw terms are 3 and −1. With radius .2 the clipped objective uses 2.4 and −1.6, averaging .4.

## 4. Does clipping guarantee a small probability change?

No. For one sampled positive advantage every feasible ratio above the upper boundary gives the same objective. Shared parameters and other samples can continue changing that probability. Measure a separate divergence.

### Can we reuse an old batch without changing the objective at a state?

For one fixed state and policies with common support, write $p$ for the behavior probabilities, $q$ for new probabilities and $A$ for fixed action advantages. The likelihood ratio changes the action measure exactly.

$$
\sum_a p_a\frac{q_a}{p_a}A_a=\sum_a q_a A_a.\tag{4}
$$

This cancellation applies to action probabilities conditional on the state. It does not change how often old rollouts visit the state. Clipping also breaks the equality deliberately. These are separate approximations.

## 5. From the equations to a decision

1. Record old log probabilities and advantages.
2. Optimize several epochs on the clipped objective.
3. Monitor divergence and collect fresh data.

**Conditions.** Compute the ratio for the recorded action using the original behavior probability.

**Failure mode.** Clamping all ratios before the minimum also silences unfavorable changes.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Clip radius | plateau width | stalled progress | large shifts |
| Epochs | sample reuse | wasted data | overfit rollout |

**Strengths**

- Simple first-order steps
- Reuses fresh batches

**Weaknesses**

- Sensitive to scaling
- No exact trust region

**Time and space.** With $E$ epochs and per-sample cost $C$, training costs $O(EBC)$ time and $O(B)$ samples plus weights. A decision uses one policy pass.

## 6. Experiment

Sweep the action probability ratio for both signs of advantage. Verify the two different plateau directions.

<details>
<summary>Interpret the comparison</summary>

Increasing the probability of a bad action remains costly above the upper limit. The two curves flatten on opposite sides.

</details>

## 7. Problem set

1. Does clipping guarantee a small probability change?
2. Find entry $(1,1)$ of **Raw terms** by pairing the first row of **Ratios** with the first column of **Advantages**. Predict the output shape first.
3. Sweep the action probability ratio for both signs of advantage. Verify the two different plateau directions.
4. Can we reuse an old batch without changing the objective at a state? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/23_ppo.ipynb) · [Trust Region Policy Optimization (TRPO)](../notes/24_trpo.md) · [Actor-Critic (A2C / A3C)](../notes/22_actor_critic.md)

Further reading · [Research paper](https://arxiv.org/abs/1707.06347)

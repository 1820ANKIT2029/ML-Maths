# 07.3f · PPO for RLHF

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/24_ppo_rlhf.md) · [Lecture](../lectures/24_ppo_rlhf.md) · [Notebook](../notebooks/24_ppo_rlhf.ipynb)

**Syllabus coverage.** PPO for RLHF

## 1. Why limit how far a token probability can change during a policy update?

PPO reuses responses sampled by an older policy. A clipped surrogate reduces the incentive to move too far in a favorable direction on those sampled tokens.

![sample replies → estimate advantages → probability ratios → clipped objective](../diagrams/24_ppo_rlhf.svg)

Record rollout probabilities while sampling. Estimate a return relative to a value baseline, compute new-to-old ratios on those same tokens and maximize the conservative surrogate.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $p_t,q_t$ | new and rollout probabilities of sampled token t |
| $r_t$ | likelihood ratio |
| $A_t$ | estimated advantage |
| $\epsilon$ | clip radius |
| $T$ | valid token count |
| $J$ | objective to maximize |
| $A$ | T advantages in a column |
| $\bar r$ | clipped ratio column |

$$
r_t=p_t/q_t,\qquad \bar r_t=\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\tag{1}
$$

An advantage compares estimated return with a value baseline. Multiply by the ratio to reweight a sampled action. For $q_t>0$ and $0<\epsilon<1$, if $A_t\ge0$ the minimum equals $A_t\min(r_t,1+\epsilon)$. When $A_t<0$, multiplication reverses the inequality, giving $A_t\max(r_t,1-\epsilon)$.

$$
J=\frac1T\mathbf1^\top\min(r\odot A,\bar r\odot A)\tag{2}
$$

Maximize this elementwise minimum. PPO clipping uses a recent rollout policy. An RLHF reward may separately penalize divergence from a fixed reference model. Clipping does not guarantee a global KL bound.

## 3. A worked example

Use **Ratio diagonal** as the left matrix and **Advantages** as the right. Predict the shape of **Raw terms** and compute the top-left entry.

![Ratio diagonal times Advantages gives Raw terms](../diagrams/matrix/24_ppo_rlhf.svg)

$$
\begin{bmatrix}3/2&0\\0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-2\end{bmatrix}=\begin{bmatrix}3\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(3/2)(2) + (0)(-2)=3$. With radius 0.2 the raw terms 3 and −1 become 2.4 and −1.6 under the pessimistic minimum.

## 4. Is an unfavorable move clipped away?

For advantage one and ratio 0.5, the minimum of 0.5 and 0.8 is 0.5. The objective still penalizes the bad move.

### What happens when advantages cancel?

Two samples with advantages $+1,-1$ and ratios $1.5,0.5$ give an unclipped mean $(1.5-0.5)/2=0.5$. At radius 0.2 the pessimistic mean is $(1.2-0.8)/2=0.2$. Zero mean advantage does not imply zero after reweighting.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Clip radius | unclipped range | updates stall | unstable policy drift |

**Strength.** Several optimization steps can use the same rollout.

**Assumptions and limitations.** Mask padding and keep rollout log probabilities fixed within an update.

**Time and space.** The surrogate takes $O(T)$ work and space after model scoring.

## 6. Experiment

Plot both signs of advantage and locate which side of the ratio interval becomes flat.

<details>
<summary>Interpret the diagnostic</summary>

A positive advantage plateaus above 1.2. A negative one plateaus below 0.8.

</details>

## 7. Problem set

1. Is an unfavorable move clipped away?
2. Use **Ratio diagonal** as the left matrix and **Advantages** as the right. Predict the shape of **Raw terms** and compute the top-left entry.
3. Plot both signs of advantage and locate which side of the ratio interval becomes flat.

[Open the problem set](../notebooks/24_ppo_rlhf.ipynb) · [Reinforcement Learning from Human Feedback](../notes/22_rlhf.md) · [Direct Preference Optimization](../notes/23_dpo.md)

Further reading · [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) · [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)

# 05.3b · Actor-Critic (A2C / A3C)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/22_actor_critic.md) · [Full lecture](../lectures/22_actor_critic.md) · [Problem set](../notebooks/22_actor_critic.ipynb)

## 1. Can the actor learn before the episode ends?

A navigation policy gets useful feedback only at the exit. A critic estimates how much progress each intermediate move made.

An actor chooses actions and a critic estimates returns. The critic supplies a short-horizon learning signal to the actor. Bootstrapping reduces dependence on noisy full trajectories while introducing dependence on critic accuracy.

![sample actions → critic TD errors → actor gradient → critic regression](../diagrams/22_actor_critic.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $V_\phi$ | critic with parameters phi |
| $\pi_\theta$ | actor |
| $S$ | matrix of log-policy gradients |
| $d$ | terminal indicator |
| $\delta$ | TD residual column |

$$
\delta=r+\gamma(1-d)\odot V_\phi(X')-V_\phi(X)\tag{1}
$$

$$
g_\theta=S^\top\delta/B,\quad L_\phi=\|V_\phi(X)-y\|^2/(2B)\tag{2}
$$

For $B$ transitions between batches $X,X'$, hold targets $y=r+\gamma(1-d)\odot V_\phi(X')$ fixed during regression. Stop the actor gradient through the residual. The displayed actor direction averages per-state contributions under the rollout distribution. For the discounted start-state objective, step $t$ carries weight $\gamma^t$. Sampling from normalized discounted visits absorbs these factors up to an overall constant. Uniform rollout sampling generally weights states differently.

With the exact value function, averaging over the successor at fixed state and action gives

$$
E[\delta\mid s,a]=Q^\pi(s,a)-V^\pi(s).\tag{3}
$$

Write $e=V_\phi-V^\pi$. Substitution adds $\gamma E[(1-d)e(S')\mid s,a]-e(s)$ to this conditional mean. The current error cancels against the policy score since $\sum_a\pi(a\mid s)\nabla\log\pi(a\mid s)=0$. The successor term can vary with the chosen action and bias the estimate. Longer returns delay the bootstrap and usually increase variance.

## 3. A worked example

Find entry $(1,1)$ of **Actor sum** by pairing the first row of **Score transpose** with the first column of **TD errors**. Predict the output shape first.

![Score transpose times TD errors gives Actor sum.](../diagrams/matrix/22_actor_critic.svg)

$$
\begin{bmatrix}1/2&-1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1/2\end{bmatrix}=\begin{bmatrix}3/4\end{bmatrix}\tag{4}
$$

The first entry is $(1/2)(1) + (-1/2)(-1/2)=3/4$. Two contributions give .75 in total, or .375 after averaging. A negative error on the second action reinforces the first.

## 4. When is an inaccurate critic harmless to a one-step actor estimate?

In a terminal bandit the only critic term is the current-state baseline. Its expectation times the score is zero. An incorrect successor estimate in a continuing process need not cancel.

### How can we interpolate between one-step and full-return feedback?

For a fixed critic, let $\delta_t=r_t+\gamma V_{t+1}-V_t$ and set $V_T=0$ at termination. Set $A_T^{(\lambda)}=0$ and weight successive residuals using $\lambda$ between zero and one. Separating the first term of the sum gives the backward recursion

$$
A_t^{(\lambda)}=\delta_t+\gamma\lambda A_{t+1}^{(\lambda)}=\sum_{k=0}^{T-t-1}(\gamma\lambda)^k\delta_{t+k}.\tag{5}
$$

At zero only the first residual survives. At one the adjacent value terms cancel, leaving $G_t-V_t$. For a truncated rollout use the final bootstrap rather than setting it to zero. This backward recursion is generalized advantage estimation.

## 5. From the equations to a decision

1. Collect a short rollout from each worker.
2. Bootstrap unfinished returns and compute advantages.
3. Aggregate synchronized gradients in A2C or apply worker updates asynchronously in A3C.

**Conditions.** Use recent policy samples. Asynchronous gradients may be stale.

**Failure mode.** Allowing actor loss to change the target value through the advantage creates an unintended gradient.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rollout length | bootstrap depth | critic bias | noisy returns |
| Worker count | parallelism | correlated data | staleness or overhead |

**Strengths**

- Frequent feedback
- Parallel collection

**Weaknesses**

- Critic bias
- Coupled optimization

**Time and space.** For $B$ transitions and joint pass cost $C$, a batch costs $O(BC)$ time and $O(B)$ transitions plus networks. Acting needs only the actor.

## 6. Experiment

Implement synchronous actor and critic updates with several one-step workers. Compare the critic with the exact expected reward.

<details>
<summary>Interpret the comparison</summary>

One-step episodes isolate the A2C batch update. The example does not simulate asynchronous workers.

</details>

## 7. Problem set

1. When is an inaccurate critic harmless to a one-step actor estimate?
2. Find entry $(1,1)$ of **Actor sum** by pairing the first row of **Score transpose** with the first column of **TD errors**. Predict the output shape first.
3. Implement synchronous actor and critic updates with several one-step workers. Compare the critic with the exact expected reward.
4. How can we interpolate between one-step and full-return feedback? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/22_actor_critic.ipynb) · [REINFORCE (Monte Carlo Policy Gradients)](../notes/21_reinforce.md) · [Proximal Policy Optimization (PPO)](../notes/23_ppo.md)

Further reading · [Research paper](https://arxiv.org/abs/1602.01783)

# 05.3b · Actor-Critic (A2C / A3C)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/22_actor_critic.md) · [Full lecture](../lectures/22_actor_critic.md) · [Problem set](../notebooks/22_actor_critic.ipynb)

### 1. The Big Picture (What & Why)

**Can the actor learn before the episode ends?**

A navigation policy gets useful feedback only at the exit. A critic estimates how much progress each intermediate move made.

- **What is it?** An actor chooses actions and a critic estimates returns. The critic supplies a short-horizon learning signal to the actor.
- **Why use it?** Bootstrapping reduces dependence on noisy full trajectories while introducing dependence on critic accuracy.
- **Real-world analogy.** A player acts while a coach evaluates the change in position.
- **Best used for.** Stochastic online control with parallel environments.

### 2. How It Works (Intuition & Algorithm)

1. Collect a short rollout from each worker.
2. Bootstrap unfinished returns and compute advantages.
3. Aggregate synchronized gradients in A2C or apply worker updates asynchronously in A3C.

### 3. Visual / Diagram

~~~text
sample actions
   |
   +--> critic TD errors
   |
   +--> actor gradient
   |
   +--> critic regression
~~~

![sample actions → critic TD errors → actor gradient → critic regression](../diagrams/22_actor_critic.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Actor sum** by pairing the first row of **Score transpose** with the first column of **TD errors**. Predict the output shape first.

![Score transpose times TD errors gives Actor sum.](../diagrams/matrix/22_actor_critic.svg)

$$
\begin{bmatrix}1/2&-1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1/2\end{bmatrix}=\begin{bmatrix}3/4\end{bmatrix}\tag{4}
$$

The first entry is $(1/2)(1) + (-1/2)(-1/2)=3/4$. Two contributions give .75 in total, or .375 after averaging. A negative error on the second action reinforces the first.

**Key assumptions.** Use recent policy samples. Asynchronous gradients may be stale.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Implement synchronous actor and critic updates with several one-step workers. Compare the critic with the exact expected reward.

**Sanity check.** One-step episodes isolate the A2C batch update. The example does not simulate asynchronous workers.

[Open the problem set](../notebooks/22_actor_critic.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Allowing actor loss to change the target value through the advantage creates an unintended gradient.

**Self-test.** When is an inaccurate critic harmless to a one-step actor estimate?

<details>
<summary>Worked solution</summary>

In a terminal bandit the only critic term is the current-state baseline. Its expectation times the score is zero. An incorrect successor estimate in a continuing process need not cancel.

</details>

**Related topics.** [REINFORCE (Monte Carlo Policy Gradients)](../notes/21_reinforce.md) · [Proximal Policy Optimization (PPO)](../notes/23_ppo.md)

# 05.3a · REINFORCE (Monte Carlo Policy Gradients)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/21_reinforce.md) · [Full lecture](../lectures/21_reinforce.md) · [Problem set](../notebooks/21_reinforce.ipynb)

### 1. The Big Picture (What & Why)

**How can a policy learn when the environment has no derivative?**

A robot flips a weighted coin to choose a path. The simulator returns a score but cannot say how that score changes with the coin's bias.

- **What is it?** REINFORCE increases the log probability of sampled choices that lead to better returns.
- **Why use it?** It differentiates the probability of a trajectory even when the simulator contains discrete events.
- **Real-world analogy.** Adjust the mix of plays after reviewing game outcomes.
- **Best used for.** Stochastic episodic policies with observable rewards.

### 2. How It Works (Intuition & Algorithm)

1. Sample an episode from the current policy.
2. Compute discounted future reward at each time.
3. Accumulate weighted score gradients before changing the policy.

### 3. Visual / Diagram

~~~text
sample trajectory
   |
   +--> compute returns backward
   |
   +--> weight log gradients
   |
   +--> ascend
~~~

![sample trajectory → compute returns backward → weight log gradients → ascend](../diagrams/21_reinforce.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\theta$ | policy parameters |
| $\xi$ | trajectory |
| $P$ | environment kernel |
| $G_t$ | discounted return from t |
| $S$ | matrix with score gradients as rows |
| $b_t$ | state baseline |
| $\gamma,\pi_\theta$ | discount and parameterized action distribution |

$$
p_\theta(\xi)=\mu(s_0)\prod_t\pi_\theta(a_t\mid s_t)P(s_{t+1},r_{t+1}\mid s_t,a_t)\tag{1}
$$

$$
J=E[G_0],\qquad \nabla J=E[S^\top w],\qquad w_t=\gamma^t(G_t-b_t)\tag{2}
$$

Take a finite trajectory including the rewards. Assume the start distribution $\mu$ and the joint reward and transition kernel are parameter independent. Use differentiable policies with fixed support and integrable returns. Differentiate the trajectory probability using $\nabla p=p\nabla\log p$. Taking logs turns the product into a sum. Only policy terms remain. Each row of $S$ is $\nabla\log\pi_\theta(a_t\mid s_t)^\top$.

Consequently $\nabla J=\sum_t E[G_0\nabla\log\pi_\theta(A_t\mid S_t)]$. Conditional on the full pre-action history $H_t$, the score has mean $\sum_a\nabla\pi_\theta(a\mid S_t)=0$. Now $G_0=\sum_{k<t}\gamma^k R_{k+1}+\gamma^t G_t$. The past sum is known given $H_t$, so its product with the score averages to zero. The same holds for $\gamma^t b_t$ when $b_t$ depends only on this history and is held fixed in the score update. Ascend by adding a positive step times the sample gradient.

#### Worked example

Find entry $(1,1)$ of **Gradient sum** by pairing the first row of **Score transpose** with the first column of **Returns**. Predict the output shape first.

![Score transpose times Returns gives Gradient sum.](../diagrams/matrix/21_reinforce.svg)

$$
\begin{bmatrix}1/2&-1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\1\end{bmatrix}=\begin{bmatrix}1\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(3) + (-1/2)(1)=1$. A fair Bernoulli policy has logit scores .5 and −.5. The two returns give a summed gradient of 1. Divide by two independent trials to estimate the expectation.

**Key assumptions.** Use samples from the current policy and sufficient regularity to exchange expectation and differentiation.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Learning rate | policy movement | slow improvement | premature saturation |
| Batch episodes | averaging | high variance | delayed updates |

**Strengths**

- No simulator gradients
- Direct policy objective

**Weaknesses**

- High variance
- Needs fresh trajectories

**Time and space.** For horizon $H$ and network cost $C$, one episode costs $O(HC)$ work and $O(H)$ stored transitions before recomputation. Acting costs one forward pass.

### 6. Practical Checks & Companion Notebook

**Experiment.** Train a Bernoulli policy for two deterministic payoffs. Compare exact gradients with Monte Carlo estimates at the initial policy, then train with a baseline.

**Sanity check.** The score of a Bernoulli draw is action minus probability. Exact expected reward provides an independent evaluation without collecting additional trajectories.

[Open the problem set](../notebooks/21_reinforce.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Using an action-dependent baseline without correction can bias the gradient.

**Self-test.** Which constant baseline makes the gradient deterministic for this fair two-action example?

<details>
<summary>Worked solution</summary>

A baseline of 2 gives $.5(3-2)=.5$ and $-.5(1-2)=.5$. Both samples equal the exact gradient. For a single score vector $s$, subtracting a constant leaves the mean gradient fixed. To minimize total variance, minimize $E[(G-b)^2\|s\|^2]$. Its derivative is $2bE[\|s\|^2]-2E[G\|s\|^2]$, so $b=E[G\|s\|^2]/E[\|s\|^2]$ when these moments are finite and the denominator is positive. A zero denominator means the score vanishes almost surely.

</details>

**Related topics.** [Actor-Critic (A2C / A3C)](../notes/22_actor_critic.md) · [Exploration vs Exploitation (epsilon-greedy, UCB, Thompson Sampling)](../notes/04_exploration_exploitation.md)

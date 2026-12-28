# 05.3e · Soft Actor-Critic (SAC)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/25_sac.md) · [Full lecture](../lectures/25_sac.md) · [Problem set](../notebooks/25_sac.ipynb)

### 1. The Big Picture (What & Why)

**How much reward is worth giving up to keep options open?**

Two steering choices have close estimated returns. Committing too early can prevent the controller from discovering a smoother route.

- **What is it?** Soft actor-critic rewards high return and policy entropy while learning from replay.
- **Why use it?** A deterministic actor may prematurely stop exploring useful alternatives.
- **Real-world analogy.** Keep several viable routes when their estimated travel times are close.
- **Best used for.** Off-policy continuous control with a stochastic actor.

### 2. How It Works (Intuition & Algorithm)

1. Draw replay transitions and sample successor actions.
2. Fit two critics to entropy-adjusted targets using the smaller frozen estimate.
3. Optimize a stochastic actor with a differentiable sample.

### 3. Visual / Diagram

~~~text
sample policy action
   |
   +--> two critics
   |
   +--> entropy-adjusted target
   |
   +--> update actor
~~~

![sample policy action → two critics → entropy-adjusted target → update actor](../diagrams/25_sac.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\pi$ | action probabilities or density |
| $\alpha$ | positive entropy temperature |
| $Q_1,Q_2$ | critics |
| $H$ | entropy |
| $q$ | finite action value vector |
| $\bar i$ | lagged copy of critic i |

$$
y=r+\gamma(1-d)[\min_i Q_{\bar i}(s',a')-\alpha\log\pi(a'\mid s')]\tag{1}
$$

$$
\max_{\pi}\ \pi^\top q+\alpha H(\pi),\quad H=-\sum_j\pi_j\log\pi_j\tag{2}
$$

The target uses reward $r$, terminal indicator $d$, discount $\gamma$, lagged critics and $a'$ from the current policy. The second equation shows a finite-action analogue of the actor problem. Enforce sum one with multiplier $\lambda$. Stationarity gives $q_j-\alpha(1+\log\pi_j)=\lambda$. Normalize the exponential to obtain

$$
\pi_j^*=\frac{\exp(q_j/\alpha)}{\sum_k\exp(q_k/\alpha)}.\tag{3}
$$

A continuous actor optimizes a sampled analogue. For a Gaussian draw $u$ with density $f$ and action $a_i=\tanh u_i$, the Jacobian is diagonal with entries $1-a_i^2$. Dividing by its determinant gives $\log\pi(a)=\log f(u)-\sum_i\log(1-a_i^2)$ in the open action cube.

#### Worked example

Find entry $(1,1)$ of **Mean reward** by pairing the first row of **Policy** with the first column of **Action scores**. Predict the output shape first.

![Policy times Action scores gives Mean reward.](../diagrams/matrix/25_sac.svg)

$$
\begin{bmatrix}3/4&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\1\end{bmatrix}=\begin{bmatrix}5/2\end{bmatrix}\tag{4}
$$

The first entry is $(3/4)(3) + (1/4)(1)=5/2$. Mean reward is 2.5. Entropy is approximately .562 nats, so the objective at temperature .5 is about 2.781.

**Key assumptions.** A density and its log probability must refer to the same action coordinates.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | randomness | collapse | weak reward preference |
| Target mixing | critic tracking | stale targets | unstable targets |

**Strengths**

- Uses replay
- Adaptive stochastic decisions

**Weaknesses**

- Two critics
- Density bookkeeping

**Time and space.** With batch $B$ and per-example actor plus critic cost $C$, updates take $O(BC)$ time plus replay and network storage. Acting needs one actor call.

### 6. Practical Checks & Companion Notebook

**Experiment.** Solve a finite-action soft improvement step for many temperatures. Compare expected reward and entropy with a grid search at one temperature.

**Sanity check.** This isolates the actor objective. The finite optimum provides an exact reference for an otherwise sampled update.

[Open the problem set](../notebooks/25_sac.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Entropy encourages diversity but cannot guarantee coverage of important states.

**Self-test.** How does the best probability ratio depend on the reward gap?

<details>
<summary>Worked solution</summary>

Divide two optimal probabilities to get $\pi_i/\pi_j=\exp((q_i-q_j)/\alpha)$. Doubling both the rewards and temperature leaves this ratio fixed. Reward scaling therefore affects exploration at fixed temperature.

</details>

**Related topics.** [Deterministic Policy Gradient (DPG)](../notes/26_dpg.md) · [TD3 (Twin Delayed DDPG)](../notes/28_td3.md)

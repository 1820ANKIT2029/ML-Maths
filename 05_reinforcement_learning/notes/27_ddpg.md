# 05.3g · Deep Deterministic Policy Gradient (DDPG)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/27_ddpg.md) · [Full lecture](../lectures/27_ddpg.md) · [Problem set](../notebooks/27_ddpg.ipynb)

### 1. The Big Picture (What & Why)

**How can the critic learn when maximizing over actions is expensive?**

A robot can apply any torque between minus one and one. Exhaustively scoring all possible torques at every update is impractical.

- **What is it?** DDPG trains a deterministic actor alongside a neural critic using stored transitions and slowly moving target networks.
- **Why use it?** A target actor proposes a continuous successor action in a single pass.
- **Real-world analogy.** Let a driver propose the steering angle and a coach rate it.
- **Best used for.** Bounded continuous control with replayable interactions.

### 2. How It Works (Intuition & Algorithm)

1. Add exploration noise while collecting transitions.
2. Fit the critic using lagged actor and critic targets.
3. Ascend through the current critic then softly update copies.

### 3. Visual / Diagram

~~~text
noisy behavior
   |
   +--> replay transitions
   |
   +--> target actor and critic
   |
   +--> update both networks
~~~

![noisy behavior → replay transitions → target actor and critic → update both networks](../diagrams/27_ddpg.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\mu_\theta,Q_\phi$ | online actor and critic |
| $\bar\theta,\bar\phi$ | target parameters |
| $B$ | batch size |
| $\tau$ | target mixing fraction |

$$
y_i=r_i+\gamma(1-d_i)Q_{\bar\phi}(s'_i,\mu_{\bar\theta}(s'_i))\tag{1}
$$

$$
L_Q=\|Q_\phi(X,A)-y\|^2/(2B),\quad L_\mu=-\mathbf1^\top Q_\phi(X,\mu_\theta(X))/B\tag{2}
$$

The stored batch contains states $X$, actions $A$, rewards $r$, next states and termination flags $d$. Use discount $\gamma$. Treat targets as constants for critic fitting. Minimize actor loss through the critic's action input with critic parameters fixed.

For either online parameter vector $w$, mix its copy after the update.

$$
\bar w_{t+1}=(1-\tau)\bar w_t+\tau w_{t+1}.\tag{3}
$$

The target changes only a fraction of the gap. This smooths sudden changes but delays useful corrections too.

#### Worked example

Find entry $(1,1)$ of **New target** by pairing the first row of **Mixing weights** with the first column of **Old and online**. Predict the output shape first.

![Mixing weights times Old and online gives New target.](../diagrams/matrix/27_ddpg.svg)

$$
\begin{bmatrix}9/10&1/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\3&1\end{bmatrix}=\begin{bmatrix}6/5&19/10\end{bmatrix}\tag{4}
$$

The first entry is $(9/10)(1) + (1/10)(3)=6/5$. Mixing ten percent of the new vector produces $(1.2,1.9)$. No transition reward enters this averaging rule directly.

**Key assumptions.** Use consistent bounded actions for collection, replay and target evaluation.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Target fraction | lag | stale critic | moving target |
| Noise scale | coverage | local trapping | clipped actions |

**Strengths**

- Continuous policy
- Reuses transitions

**Weaknesses**

- Overestimation
- Fragile to critic errors

**Time and space.** With batch $B$ and combined per-row cost $C$ use $O(BC)$ work plus target copies and replay. Evaluation requires one actor call.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit a scalar actor and quadratic critic on a continuing one-state task with reward minus squared distance from .4. Compare two target speeds.

**Sanity check.** The critic uses fixed replay actions. The optimal action stays .4 whatever continuation constant the target adds. Track the target lag separately.

[Open the problem set](../notebooks/27_ddpg.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Fitting the actor to the stored action would imitate behavior instead of maximizing the critic.

**Self-test.** How long does the original target survive?

<details>
<summary>Worked solution</summary>

With fixed online weights $w$, subtract $w$ from both sides to obtain $\bar w_{t+1}-w=(1-\tau)(\bar w_t-w)$. Iterating, the gap after $k$ steps is $(1-\tau)^k$ times its original value. A small mixing fraction can retain outdated values for many updates.

</details>

**Related topics.** [Deterministic Policy Gradient (DPG)](../notes/26_dpg.md) · [TD3 (Twin Delayed DDPG)](../notes/28_td3.md)

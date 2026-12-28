# 05.3g · Deep Deterministic Policy Gradient (DDPG)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/27_ddpg.md) · [Full lecture](../lectures/27_ddpg.md) · [Problem set](../notebooks/27_ddpg.ipynb)

## 1. How can the critic learn when maximizing over actions is expensive?

A robot can apply any torque between minus one and one. Exhaustively scoring all possible torques at every update is impractical.

DDPG trains a deterministic actor alongside a neural critic using stored transitions and slowly moving target networks. A target actor proposes a continuous successor action in a single pass.

![noisy behavior → replay transitions → target actor and critic → update both networks](../diagrams/27_ddpg.svg)

## 2. Mathematical formulation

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

## 3. A worked example

Find entry $(1,1)$ of **New target** by pairing the first row of **Mixing weights** with the first column of **Old and online**. Predict the output shape first.

![Mixing weights times Old and online gives New target.](../diagrams/matrix/27_ddpg.svg)

$$
\begin{bmatrix}9/10&1/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\3&1\end{bmatrix}=\begin{bmatrix}6/5&19/10\end{bmatrix}\tag{4}
$$

The first entry is $(9/10)(1) + (1/10)(3)=6/5$. Mixing ten percent of the new vector produces $(1.2,1.9)$. No transition reward enters this averaging rule directly.

## 4. How long does the original target survive?

With fixed online weights $w$, subtract $w$ from both sides to obtain $\bar w_{t+1}-w=(1-\tau)(\bar w_t-w)$. Iterating, the gap after $k$ steps is $(1-\tau)^k$ times its original value. A small mixing fraction can retain outdated values for many updates.

### What fixed point should the scalar critic reach?

For one self-looping state let $r(a)=-(a-.4)^2$ and hold the policy action $u$ fixed. For $0\le\gamma<1$, $V^u=r(u)+\gamma V^u$ gives $V^u=r(u)/(1-\gamma)$. Taking $a$ once and then using $u$ forever gives $r(a)+\gamma V^u$, so

$$
Q^u(a)=-(a-.4)^2-\frac{\gamma}{1-\gamma}(u-.4)^2.\tag{5}
$$

The continuation affects only the intercept. In the basis $(1,a,a^2)$ the exact slope and quadratic coefficients are .8 and −1. Their derivative $.8-2a$ points toward .4. These provide a check independent of the learned target network.

## 5. From the equations to a decision

1. Add exploration noise while collecting transitions.
2. Fit the critic using lagged actor and critic targets.
3. Ascend through the current critic then softly update copies.

**Conditions.** Use consistent bounded actions for collection, replay and target evaluation.

**Failure mode.** Fitting the actor to the stored action would imitate behavior instead of maximizing the critic.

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

## 6. Experiment

Fit a scalar actor and quadratic critic on a continuing one-state task with reward minus squared distance from .4. Compare two target speeds.

<details>
<summary>Interpret the comparison</summary>

The critic uses fixed replay actions. The optimal action stays .4 whatever continuation constant the target adds. Track the target lag separately.

</details>

## 7. Problem set

1. How long does the original target survive?
2. Find entry $(1,1)$ of **New target** by pairing the first row of **Mixing weights** with the first column of **Old and online**. Predict the output shape first.
3. Fit a scalar actor and quadratic critic on a continuing one-state task with reward minus squared distance from .4. Compare two target speeds.
4. What fixed point should the scalar critic reach? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/27_ddpg.ipynb) · [Deterministic Policy Gradient (DPG)](../notes/26_dpg.md) · [TD3 (Twin Delayed DDPG)](../notes/28_td3.md)

Further reading · [Research paper](https://arxiv.org/abs/1509.02971)

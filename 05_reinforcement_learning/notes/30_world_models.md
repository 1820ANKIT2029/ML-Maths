# 05.4b · World Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/30_world_models.md) · [Full lecture](../lectures/30_world_models.md) · [Problem set](../notebooks/30_world_models.ipynb)

### 1. The Big Picture (What & Why)

**Does a good next-frame prediction make a good simulator?**

A camera sees the same position twice, once moving left and once moving right. A predictor using that frame alone averages incompatible futures.

- **What is it?** A world model learns a representation and predicts future observations or latent states under proposed actions.
- **Why use it?** It lets a controller compare hypothetical decisions without executing each one.
- **Real-world analogy.** Practice a maneuver in a simulator learned from previous trips.
- **Best used for.** Dynamics learning from sequential observations and controls.

### 2. How It Works (Intuition & Algorithm)

1. Encode observations and retain enough history to infer motion.
2. Fit action-conditioned dynamics and reward heads.
3. Roll out proposed controls and compare predictions with held-out trajectories.

### 3. Visual / Diagram

~~~text
encode observation
   |
   +--> update memory
   |
   +--> predict next latent
   |
   +--> roll forward
~~~

![encode observation → update memory → predict next latent → roll forward](../diagrams/30_world_models.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $z_t$ | latent state column |
| $a_t$ | control |
| $F,G$ | local dynamics and control matrices |
| $Z,U,Y$ | current state, action and next state rows |
| $W$ | stacked coefficients |

$$
z_{t+1}=Fz_t+Ga_t+\epsilon_t,\quad X=[Z,U],\quad W=[F,G]^\top\tag{1}
$$

$$
\min_W\|Y-XW\|_F^2\tag{2}
$$

For conditional mean prediction assume $E[\epsilon_t\mid z_t,a_t]=0$. A perturbation $D$ of $W$ changes the squared norm to first order by $2\langle XW-Y,XD\rangle_F=2\langle X^\top(XW-Y),D\rangle_F$. Thus $X^\top XW=X^\top Y$ at the minimum. Full column rank gives a unique solution. A neural world model may instead train an encoder, recurrent state, stochastic transition and decoder by likelihood.

For the rollout bound compare deterministic transitions $\hat f,f$ under identical actions. Assume $\|\hat f(z,a)-f(z,a)\|\le\eta$ throughout the rollout region and that $f$ is $L$-Lipschitz in state. Insert $f(\hat z_t,a_t)$ between $\hat f(\hat z_t,a_t)$ and $f(z_t,a_t)$. The two distances are bounded by $\eta$ and $L\|\hat z_t-z_t\|$. Starting at $e_0=0$ and iterating gives

$$
e_{t+1}\le\eta+Le_t,\qquad e_H\le\eta\sum_{j=0}^{H-1}L^j\tag{3}
$$

Here $e_t$ is state error from a common start. Repeated prediction feeds its own errors back into the next input.

#### Worked example

Find entry $(1,1)$ of **Next state** by pairing the first row of **Dynamics** with the first column of **Position speed control**. Predict the output shape first.

![Dynamics times Position speed control gives Next state.](../diagrams/matrix/30_world_models.svg)

$$
\begin{bmatrix}1&1/2&0\\0&9/10&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\\-1/5\end{bmatrix}=\begin{bmatrix}5/2\\7/10\end{bmatrix}\tag{4}
$$

The first entry is $(1)(2) + (1/2)(1) + (0)(-1/5)=5/2$. Position advances to 2.5 and speed falls to .7. Removing speed from the representation would lose the direction of travel.

**Key assumptions.** Split trajectories before fitting. Compare rollouts on controls outside the training trajectories.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Latent dimension | memory | state aliasing | costly model |
| Rollout horizon | planning depth | myopic plans | error accumulation |

**Strengths**

- Counterfactual planning
- Reusable representations

**Weaknesses**

- Distribution shift
- Compounding errors

**Time and space.** For $N$ rows of width $p$, dense least squares takes $O(Np^2)$ time for $N\ge p$ and $O(Np)$ memory. A dense step costs at most $O(p^2)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit linear dynamics on noisy training transitions. Compare one-step and recursive errors on an independent noiseless trajectory.

**Sanity check.** A learned linear transition isolates the dynamics component. Noise is added to training targets only. Compare errors as the rollout length grows.

[Open the problem set](../notebooks/30_world_models.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Teacher-forced prediction uses true past observations and can hide free-rollout drift.

**Self-test.** What happens to the error bound for stable dynamics?

<details>
<summary>Worked solution</summary>

If $L<1$ then the sum is at most $1/(1-L)$. At $L=1$ the bound grows linearly with horizon. For $L>1$ even tiny initial modeling errors can be amplified exponentially.

</details>

**Related topics.** [Model Predictive Control (MPC)](../notes/31_mpc.md) · [Dreamer](../notes/33_dreamer.md)

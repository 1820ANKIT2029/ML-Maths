# 05.4b · World Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/30_world_models.md) · [Full lecture](../lectures/30_world_models.md) · [Problem set](../notebooks/30_world_models.ipynb)

## 1. Does a good next-frame prediction make a good simulator?

A camera sees the same position twice, once moving left and once moving right. A predictor using that frame alone averages incompatible futures.

A world model learns a representation and predicts future observations or latent states under proposed actions. It lets a controller compare hypothetical decisions without executing each one.

![encode observation → update memory → predict next latent → roll forward](../diagrams/30_world_models.svg)

## 2. Mathematical formulation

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

## 3. A worked example

Find entry $(1,1)$ of **Next state** by pairing the first row of **Dynamics** with the first column of **Position speed control**. Predict the output shape first.

![Dynamics times Position speed control gives Next state.](../diagrams/matrix/30_world_models.svg)

$$
\begin{bmatrix}1&1/2&0\\0&9/10&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\\-1/5\end{bmatrix}=\begin{bmatrix}5/2\\7/10\end{bmatrix}\tag{4}
$$

The first entry is $(1)(2) + (1/2)(1) + (0)(-1/5)=5/2$. Position advances to 2.5 and speed falls to .7. Removing speed from the representation would lose the direction of travel.

## 4. What happens to the error bound for stable dynamics?

If $L<1$ then the sum is at most $1/(1-L)$. At $L=1$ the bound grows linearly with horizon. For $L>1$ even tiny initial modeling errors can be amplified exponentially.

### Can a single observation recover a hidden velocity?

Let the linear state be position and velocity. The camera matrix $C=[1,0]$ gives only position. For zero control and the dynamics in the example, stack two noiseless successive observations.

$$
\begin{bmatrix}o_t\\o_{t+1}\end{bmatrix}=\begin{bmatrix}C\\CF\end{bmatrix}z_t=\begin{bmatrix}1&0\\1&.5\end{bmatrix}z_t.\tag{5}
$$

This matrix has determinant .5. The velocity is twice the observed position change. Measurement noise is amplified by differencing, which motivates a probabilistic filter rather than treating the difference as exact.

## 5. From the equations to a decision

1. Encode observations and retain enough history to infer motion.
2. Fit action-conditioned dynamics and reward heads.
3. Roll out proposed controls and compare predictions with held-out trajectories.

**Conditions.** Split trajectories before fitting. Compare rollouts on controls outside the training trajectories.

**Failure mode.** Teacher-forced prediction uses true past observations and can hide free-rollout drift.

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

## 6. Experiment

Fit linear dynamics on noisy training transitions. Compare one-step and recursive errors on an independent noiseless trajectory.

<details>
<summary>Interpret the comparison</summary>

A learned linear transition isolates the dynamics component. Noise is added to training targets only. Compare errors as the rollout length grows.

</details>

## 7. Problem set

1. What happens to the error bound for stable dynamics?
2. Find entry $(1,1)$ of **Next state** by pairing the first row of **Dynamics** with the first column of **Position speed control**. Predict the output shape first.
3. Fit linear dynamics on noisy training transitions. Compare one-step and recursive errors on an independent noiseless trajectory.
4. Can a single observation recover a hidden velocity? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/30_world_models.ipynb) · [Model Predictive Control (MPC)](../notes/31_mpc.md) · [Dreamer](../notes/33_dreamer.md)

Further reading · [Research paper](https://arxiv.org/abs/1803.10122)

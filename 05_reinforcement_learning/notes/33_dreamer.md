# 05.4e · Dreamer

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/33_dreamer.md) · [Full lecture](../lectures/33_dreamer.md) · [Problem set](../notebooks/33_dreamer.ipynb)

### 1. The Big Picture (What & Why)

**How can imagined experience train an actor?**

A robot has recorded short trials. Its learned dynamics can predict the consequences of actions from compact states, allowing practice between real trials.

- **What is it?** Dreamer learns a latent world model and improves an actor and critic using imagined trajectories.
- **Why use it?** It reuses observations through multi-step latent rollouts without solving a new optimization problem at every real decision.
- **Real-world analogy.** Rehearse movements mentally before practicing them physically.
- **Best used for.** Observation-rich control where real interactions are limited.

### 2. How It Works (Intuition & Algorithm)

1. Learn latent dynamics, reward and observation models from recorded sequences.
2. Start imagination from inferred states and generate policy actions.
3. Fit a value head to bootstrapped returns and improve the actor.

### 3. Visual / Diagram

~~~text
infer latent state
   |
   +--> imagine actions
   |
   +--> build lambda returns
   |
   +--> train actor and critic
~~~

![infer latent state → imagine actions → build lambda returns → train actor and critic](../diagrams/33_dreamer.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $z_t$ | latent state |
| $f$ | learned transition |
| $\mu_\theta$ | actor |
| $v$ | critic |
| $\lambda$ | trace mixing coefficient |
| $H$ | imagination length |
| $\gamma,r_t$ | discount and predicted reward |

$$
z_{t+1}=f(z_t,\mu_\theta(z_t)),\quad G_t=r_t+\gamma[(1-\lambda)v(z_{t+1})+\lambda G_{t+1}]\tag{1}
$$

$$
G_H=v(z_H),\qquad \max_\theta E[G_0]\tag{2}
$$

This differentiable deterministic case suppresses sampling and uses fixed discount $\gamma$. Predicted rewards are $r_t$. Fit the critic to detached $G_t$. During actor updates keep model weights fixed but allow gradients through imagined states. For state sensitivity $D_t=\partial z_t/\partial\theta$ the chain rule yields

$$
D_{t+1}=(f_z+f_a\mu_z)D_t+f_a\mu_\theta',\tag{3}
$$

where subscripts denote partial Jacobians and $\mu_\theta'$ differentiates parameters at fixed state. Their products can amplify both useful gradients and model errors. Stochastic versions use latent distributions and corresponding gradient estimators.

#### Worked example

Find entry $(1,1)$ of **Continuation** by pairing the first row of **Return mixing** with the first column of **Critic and return**. Predict the output shape first.

![Return mixing times Critic and return gives Continuation.](../diagrams/matrix/33_dreamer.svg)

$$
\begin{bmatrix}1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\end{bmatrix}=\begin{bmatrix}3\end{bmatrix}\tag{4}
$$

The first entry is $(1/2)(2) + (1/2)(4)=3$. With trace weight .5 the mixed continuation is 3. Reward 1 and discount .9 give target 3.7.

**Key assumptions.** The learned latent state should predict control-relevant rewards and dynamics.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Horizon | imagination depth | little credit transfer | model drift |
| Trace weight | bootstrap mix | critic sensitivity | long rollout error |

**Strengths**

- Uses learned dynamics
- Fast policy at deployment

**Weaknesses**

- Model error
- Long gradient chains

**Time and space.** For $B$ starts and $H$ steps of cost $C$, training costs $O(BHC)$ with activations stored across the rollout. Acting uses encoder, state update and policy.

### 6. Practical Checks & Companion Notebook

**Experiment.** Optimize a feedback gain through a fixed differentiable latent simulator with a zero terminal critic. Compare imagined and true returns for two model slopes.

**Sanity check.** This isolates the continuous actor path at trace weight one. It does not train the encoder. The true simulator is used only for evaluation.

[Open the problem set](../notebooks/33_dreamer.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** High imagined return can coexist with poor real behavior.

**Self-test.** What do the two endpoints of the trace weight mean?

<details>
<summary>Worked solution</summary>

At zero each target uses one reward and the next critic. At one, repeated substitution gives all imagined rewards through the horizon plus $\gamma^H v(z_H)$ for the initial target. A terminal state contributes zero bootstrap.

</details>

**Related topics.** [World Models](../notes/30_world_models.md) · [Deterministic Policy Gradient (DPG)](../notes/26_dpg.md)

# 05.2d · Deep Q-Networks (DQN)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/14_dqn.md) · [Full lecture](../lectures/14_dqn.md) · [Problem set](../notebooks/14_dqn.ipynb)

### 1. The Big Picture (What & Why)

**How can one update change many state values?**

A cart's position is continuous. A separate table cell for every coordinate would rarely receive a second visit. A network can reuse features across nearby positions.

- **What is it?** A deep Q-network maps an observation to a vector of action values and learns from stored transitions.
- **Why use it?** Shared features generalize across states. Replay and a delayed target network reduce correlations and rapid target movement.
- **Real-world analogy.** Keep a fixed answer key while revising a batch of practice problems.
- **Best used for.** Discrete actions with high-dimensional observations.

### 2. How It Works (Intuition & Algorithm)

1. Collect exploratory transitions into a buffer.
2. Build targets using a periodically copied network.
3. Differentiate only the online selected outputs and refresh the copy.

### 3. Visual / Diagram

~~~text
sample replay batch
   |
   +--> gather chosen Q
   |
   +--> compute frozen targets
   |
   +--> update online network
~~~

![sample replay batch → gather chosen Q → compute frozen targets → update online network](../diagrams/14_dqn.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Q_\theta,Q_{\bar\theta}$ | online and target networks |
| $X$ | batch of B states |
| $M$ | B by m one-hot action mask |
| $r,d$ | reward and termination columns |
| $\gamma$ | discount |

$$
q=(M\odot Q_\theta(X))\mathbf1,\quad y=r+\gamma(1-d)\odot\max_{\rm row} Q_{\bar\theta}(X')\tag{1}
$$

$$
L=\|q-y\|^2/(2B)\tag{2}
$$

Each row maximum is across actions at the successor state in $X'$. Treat the target as fixed. With $J$ the Jacobian of selected predictions with respect to the online parameters, the chain rule gives

$$
\nabla_\theta L=J^\top(q-y)/B.\tag{3}
$$

For a linear head $Q_\theta(X)=XW$, the output gradient is $M\odot[(q-y)\mathbf1^\top]/B$ since each selected score is a masked row sum. Left-multiplying by $X^\top$ gives the weight gradient. More generally, use $q(\theta+\Delta\theta)\approx q(\theta)+J\Delta\theta$ with $\Delta\theta=-\eta\nabla_\theta L$. A small gradient step changes predictions to first order by $-\eta JJ^\top(q-y)/B$ for learning rate $\eta$. Off-diagonal entries explain why one example can alter a different prediction.

#### Worked example

Find entry $(1,1)$ of **Action values** by pairing the first row of **Hidden activations** with the first column of **Output weights**. Predict the output shape first.

![Hidden activations times Output weights gives Action values.](../diagrams/matrix/14_dqn.svg)

$$
\begin{bmatrix}1&0\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\2&-1\end{bmatrix}=\begin{bmatrix}1&2\\5&0\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1) + (0)(2)=1$. The second state produces scores 5 and 0. For a sampled second action the loss uses 0 even though a greedy policy would choose the first action.

**Key assumptions.** Replay must cover relevant state-action pairs. Store terminal and timeout flags separately.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Copy period | target lag | unstable feedback | slow propagation |
| Batch size | gradient averaging | noisy updates | expensive steps |

**Strengths**

- Feature sharing
- Reuses experience

**Weaknesses**

- Training can diverge
- Replay costs memory

**Time and space.** For network cost $C$ per example, updates cost $O(BC)$ and acting $O(C)$. Store two networks, activations and the replay buffer.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit a two-state network from a complete replay buffer. Compare target-copy periods 1 and 20 using error against exact values.

**Sanity check.** The terminal state here is outside the two decision states. The second state's two actions terminate, so their targets never bootstrap.

[Open the problem set](../notebooks/14_dqn.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** A falling loss against stale targets alone cannot establish policy improvement.

**Self-test.** Why should the target calculation be excluded from differentiation?

<details>
<summary>Worked solution</summary>

For a shared scalar parameter with prediction $w$ and target $1+\gamma w$, the frozen-target derivative is $w-1-\gamma w$. Differentiating through the target multiplies this by $1-\gamma$. The two updates implement different objectives.

</details>

**Related topics.** [Double DQN](../notes/15_double_dqn.md) · [Prioritized Experience Replay](../notes/17_prioritized_replay.md)

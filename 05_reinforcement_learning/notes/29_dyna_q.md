# 05.4a · Dyna-Q

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/29_dyna_q.md) · [Full lecture](../lectures/29_dyna_q.md) · [Problem set](../notebooks/29_dyna_q.ipynb)

### 1. The Big Picture (What & Why)

**How can one real reward improve decisions several steps earlier?**

A robot reaches the goal once. Updating the last move alone leaves earlier locations unchanged until the next traversal.

- **What is it?** Dyna-Q interleaves real Q-learning with simulated experience from a learned transition model.
- **Why use it?** Planning backups reuse each observation without waiting for another real visit.
- **Real-world analogy.** Rehearse a newly discovered shortcut between outings.
- **Best used for.** Discrete environments with cheap, reliable local models.

### 2. How It Works (Intuition & Algorithm)

1. Update a real state-action pair by Q-learning.
2. Store its outcome or update an empirical distribution.
3. Sample previous pairs and apply the same rule to simulated transitions.

### 3. Visual / Diagram

~~~text
real transition
   |
   +--> update Q and model
   |
   +--> sample known pair
   |
   +--> repeat backup
~~~

![real transition → update Q and model → sample known pair → repeat backup](../diagrams/29_dyna_q.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Q$ | state by action estimates |
| $\hat P_a,\hat r_a$ | learned dynamics and reward column |
| $v$ | row maxima of Q |
| $\alpha$ | step size |
| $k$ | planning steps |
| $\gamma,d$ | discount and terminal indicator |

$$
\hat y_a=\hat r_a+\gamma\hat P_a v,\qquad v_i=\max_jQ_{ij}\tag{1}
$$

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma(1-d)v_{s'}-Q(s,a)]\tag{2}
$$

For a simulation draw reward $r$, successor $s'$ and terminal flag $d$ from the learned model. The conditional expected sample target equals the displayed model backup using a zero-valued terminal state. A deterministic model needs only the latest outcome per visited pair.

On a chain, one exact reverse sweep propagates a terminal prize through every predecessor. Random planning may revisit the wrong pair first. Extra planning reduces delay but can also propagate stale transitions.

#### Worked example

Find entry $(1,1)$ of **Next values** by pairing the first row of **Learned transitions** with the first column of **State values**. Predict the output shape first.

![Learned transitions times State values gives Next values.](../diagrams/matrix/29_dyna_q.svg)

$$
\begin{bmatrix}0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\0\\1\end{bmatrix}=\begin{bmatrix}0\\1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (1)(0) + (0)(1)=0$. At discount .9 with zero immediate rewards the second row now gets .9. Repeating the backup sends .81 to the first row.

**Key assumptions.** Store only observed pairs unless deliberately supplying a model prior.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Planning count | reuse per step | slow propagation | stale model dominance |
| Step size | update strength | slow correction | noisy sweeps |

**Strengths**

- Improves sample efficiency
- Simple reuse

**Weaknesses**

- Model bias
- Extra planning work

**Time and space.** With $m$ actions a real step costs $O((k+1)m)$ and greedy acting costs $O(m)$. A deterministic table stores $O(nm)$ entries for $n$ states.

### 6. Practical Checks & Companion Notebook

**Experiment.** Train on a five-step chain. Compare start values after identical real episodes with zero and ten random planning steps per transition.

**Sanity check.** With one action the table is a vector. The exact start value is .9 to the fourth power because the first four rewards are zero.

[Open the problem set](../notebooks/29_dyna_q.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** A single last outcome is unreliable for stochastic transitions.

**Self-test.** Can more planning correct a wrong model without new data?

<details>
<summary>Worked solution</summary>

No. A self-loop with predicted reward one converges under repeated backups to $1/(1-\gamma)$. If its real reward is zero, every additional exact model sweep reinforces an incorrect fixed point.

</details>

**Related topics.** [Q-Learning](../notes/11_q_learning.md) · [MBPO](../notes/34_mbpo.md)

# 05.1e · Reward Shaping & Potential-Based Shaping

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/05_reward_shaping.md) · [Full lecture](../lectures/05_reward_shaping.md) · [Problem set](../notebooks/05_reward_shaping.ipynb)

### 1. The Big Picture (What & Why)

**Can a hint change the best route?**

A delivery robot earns one reward at the door. Paying it each time it moves closer may encourage circling back to collect the same bonus.

- **What is it?** Potential shaping gives intermediate feedback by rewarding changes in a state score.
- **Why use it?** Arbitrary bonuses change incentives. A discounted difference can preserve policy rankings.
- **Real-world analogy.** Return a refundable deposit when the trip ends.
- **Best used for.** Sparse rewards with a useful progress estimate.

### 2. How It Works (Intuition & Algorithm)

1. Choose a bounded potential on states.
2. Add the discounted change to every transition reward.
3. Evaluate the learned policy using original rewards.

### 3. Visual / Diagram

~~~text
state potential
   |
   +--> discount successor
   |
   +--> subtract current
   |
   +--> add to reward
~~~

![state potential → discount successor → subtract current → add to reward](../diagrams/05_reward_shaping.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\Phi$ | state potential column |
| $P_a$ | transition matrix under action a |
| $F$ | added reward |
| $\gamma$ | discount |
| $T$ | trajectory length |

$$
F(s,a,s')=\gamma\Phi(s')-\Phi(s),\qquad r'_a=r_a+(\gamma P_a-I)\Phi\tag{1}
$$

$$
G'_0=\sum_{t=0}^{T-1}\gamma^t(R_{t+1}+F_t)\tag{2}
$$

Expand the sum. Each interior potential appears once from entering the state and once with opposite sign from leaving it. The powers match because the shaping term itself discounts the successor.

$$
G'_0-G_0=-\Phi(S_0)+\gamma^T\Phi(S_T).\tag{3}
$$

Here $G_0$ is original discounted return. With zero terminal potential, or a bounded potential and infinite discounted horizon, only the starting offset survives. It is common to all actions at that state.

#### Worked example

Find entry $(1,1)$ of **Bonuses** by pairing the first row of **Difference operator** with the first column of **Potential**. Predict the output shape first.

![Difference operator times Potential gives Bonuses.](../diagrams/matrix/05_reward_shaping.svg)

$$
\begin{bmatrix}-1&1/2&0\\0&-1&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}-2\\-1\\0\end{bmatrix}=\begin{bmatrix}3/2\\1\end{bmatrix}\tag{4}
$$

The first entry is $(-1)(-2) + (1/2)(-1) + (0)(0)=3/2$. At discount .5 the bonuses are 1.5 and 1. Their discounted sum is 2, exactly minus the initial potential.

**Key assumptions.** Use the same discount in both calculations and a fixed starting distribution.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Potential scale | hint size | little signal | large transient targets |
| Discount | future weight | short horizon | slow propagation |

**Strengths**

- Dense feedback
- Exact ranking guarantee under conditions

**Weaknesses**

- Needs domain knowledge
- Boundary errors alter policy

**Time and space.** A table uses $O(n)$ space for $n$ states. Each training transition adds two constant-time lookups. Deployment needs no bonus.

### 6. Practical Checks & Companion Notebook

**Experiment.** Try three potential scales on a two-step path. Then break the boundary condition and measure the leftover term.

**Sanity check.** The whole path matters. The first bonus alone cannot tell you how much return changed.

[Open the problem set](../notebooks/05_reward_shaping.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** A timeout is not necessarily a true terminal state.

**Self-test.** Why can a nonzero terminal potential reverse a ranking?

<details>
<summary>Worked solution</summary>

Two one-step routes pay 1 and 0. Give their terminal states potentials 0 and 3, start at potential zero and use discount .5. The shaped totals become 1 and 1.5. The last term now depends on the chosen action.

</details>

**Related topics.** [Discount Factor (gamma)](../notes/06_discount_factor.md) · [Goal-Conditioned RL](../notes/41_goal_conditioned_rl.md)

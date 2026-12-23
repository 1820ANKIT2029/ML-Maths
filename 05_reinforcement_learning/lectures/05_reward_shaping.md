# 05.1e · Reward Shaping & Potential-Based Shaping

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/05_reward_shaping.md) · [Full lecture](../lectures/05_reward_shaping.md) · [Problem set](../notebooks/05_reward_shaping.ipynb)

## 1. Can a hint change the best route?

A delivery robot earns one reward at the door. Paying it each time it moves closer may encourage circling back to collect the same bonus.

Potential shaping gives intermediate feedback by rewarding changes in a state score. Arbitrary bonuses change incentives. A discounted difference can preserve policy rankings.

![state potential → discount successor → subtract current → add to reward](../diagrams/05_reward_shaping.svg)

## 2. Mathematical formulation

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

## 3. A worked example

Find entry $(1,1)$ of **Bonuses** by pairing the first row of **Difference operator** with the first column of **Potential**. Predict the output shape first.

![Difference operator times Potential gives Bonuses.](../diagrams/matrix/05_reward_shaping.svg)

$$
\begin{bmatrix}-1&1/2&0\\0&-1&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}-2\\-1\\0\end{bmatrix}=\begin{bmatrix}3/2\\1\end{bmatrix}\tag{4}
$$

The first entry is $(-1)(-2) + (1/2)(-1) + (0)(0)=3/2$. At discount .5 the bonuses are 1.5 and 1. Their discounted sum is 2, exactly minus the initial potential.

## 4. Why can a nonzero terminal potential reverse a ranking?

Two one-step routes pay 1 and 0. Give their terminal states potentials 0 and 3, start at potential zero and use discount .5. The shaped totals become 1 and 1.5. The last term now depends on the chosen action.

### Do shaped action values preserve advantages?

Condition the telescoping identity on the current state and chosen first action. With a vanishing boundary term, the shaping offset is independent of that action. Averaging over actions produces the same shift in state value.

$$
Q'^\pi(s,a)=Q^\pi(s,a)-\Phi(s),\quad V'^\pi(s)=V^\pi(s)-\Phi(s),\quad A'^\pi=A^\pi.\tag{5}
$$

Subtracting the same quantity leaves every pairwise action gap unchanged. Estimated gaps can still evolve differently during training because initial values, feature restrictions and finite experience affect the updates.

## 5. From the equations to a decision

1. Choose a bounded potential on states.
2. Add the discounted change to every transition reward.
3. Evaluate the learned policy using original rewards.

**Conditions.** Use the same discount in both calculations and a fixed starting distribution.

**Failure mode.** A timeout is not necessarily a true terminal state.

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

## 6. Experiment

Try three potential scales on a two-step path. Then break the boundary condition and measure the leftover term.

<details>
<summary>Interpret the comparison</summary>

The whole path matters. The first bonus alone cannot tell you how much return changed.

</details>

## 7. Problem set

1. Why can a nonzero terminal potential reverse a ranking?
2. Find entry $(1,1)$ of **Bonuses** by pairing the first row of **Difference operator** with the first column of **Potential**. Predict the output shape first.
3. Try three potential scales on a two-step path. Then break the boundary condition and measure the leftover term.
4. Do shaped action values preserve advantages? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/05_reward_shaping.ipynb) · [Discount Factor (gamma)](../notes/06_discount_factor.md) · [Goal-Conditioned RL](../notes/41_goal_conditioned_rl.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)

# 05.1c · Policy vs Value Functions (V★, Q★, A★)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/03_policy_value_functions.md) · [Full lecture](../lectures/03_policy_value_functions.md) · [Problem set](../notebooks/03_policy_value_functions.ipynb)

## 1. Does a good action always have positive advantage?

Two dispatch choices earn 6 and 2 including future trips. Calling the first choice good requires knowing which action the current dispatcher would usually take.

A policy chooses actions. A value estimates return. Advantage measures an action's improvement over the current policy at the same state. A single state score cannot tell us which alternative to prefer.

![action values Q → policy weights → state value V → center to get A](../diagrams/03_policy_value_functions.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $Q,\Pi$ | state by action tables of returns and probabilities |
| $V$ | state value column |
| $A$ | advantage table |
| $\mathbf1$ | column of ones over actions |
| $\odot$ | entrywise multiplication |

$$
V^\pi=(\Pi\odot Q^\pi)\mathbf1,\qquad A^\pi=Q^\pi-V^\pi\mathbf1^\top\tag{1}
$$

$$
Q^*(s,a)=r(s,a)+\gamma E[V^*(S')\mid s,a],\qquad V^*(s)=\max_a Q^*(s,a)\tag{2}
$$

The first action fixes a conditional return $Q^\pi(s,a)$. Total expectation over that first action recovers $V^\pi(s)$. Subtract the same baseline from all actions and average again.

$$
\sum_a\pi(a\mid s)A^\pi(s,a)=V^\pi(s)-V^\pi(s)\sum_a\pi(a\mid s)=0.\tag{3}
$$

In the optimal equations $r$ is expected immediate reward, $S'$ the successor and $\gamma$ the discount. Because the optimal value is the row maximum, $A^*=Q^*-V^*$ is nonpositive for every action. Zero indicates an optimal action, possibly one of several ties.

## 3. A worked example

Find entry $(1,1)$ of **State values** by pairing the first row of **Action values** with the first column of **Shared policy**. Predict the output shape first.

![Action values times Shared policy gives State values.](../diagrams/matrix/03_policy_value_functions.svg)

$$
\begin{bmatrix}6&2\\1&5\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}5\\2\end{bmatrix}\tag{4}
$$

The first entry is $(6)(3/4) + (2)(1/4)=5$. Treat the table as returns for a single decision, or freeze the continuation policy. Then changing the first action probabilities leaves both rows of $Q$ fixed. A shared policy gives values 5 and 2. In the first state the advantages are 1 and −3. In the second they are −1 and 3. The shared vector works here because both states use the same action probabilities.

## 4. Does choosing only an action with positive current advantage improve the whole policy?

For a discounted model, any new policy with nonnegative expected old advantage in every state satisfies $T_{\rm new}V^\pi\ge V^\pi$. Repeated monotone backups preserve that inequality and converge to the new value. Improving one state while worsening others does not meet this sufficient condition.

### How much does an improved policy gain?

Write $b(s)=\sum_a\pi'(a\mid s)A^\pi(s,a)$. Add and subtract $\gamma P_{\pi'}V^\pi$ in the difference of the two Bellman equations. Indeed, $b=r_{\pi'}+\gamma P_{\pi'}V^\pi-V^\pi$ by the definition of advantage. The remaining term propagates future gains. For $0\le\gamma<1$, the inverse below equals $\sum_{k\ge0}\gamma^kP_{\pi'}^k$ because multiplying the partial sum through order $K$ by $I-\gamma P_{\pi'}$ leaves $I-\gamma^{K+1}P_{\pi'}^{K+1}$, whose last term vanishes.

$$
V^{\pi'}-V^\pi=b+\gamma P_{\pi'}(V^{\pi'}-V^\pi)=(I-\gamma P_{\pi'})^{-1}b.\tag{5}
$$

This explains why a change at one state also matters upstream. Multiplying by an initial distribution weights advantages by discounted visits under the new policy. Replacing those visits by old ones is a local approximation used in policy search.

## 5. From the equations to a decision

1. Compute the return for each possible first action followed by the policy.
2. Average these action values with the policy probabilities.
3. Subtract that state average to judge each action.

**Conditions.** Compare returns with the same continuation policy and consistent horizon.

**Failure mode.** An action with zero optimal advantage can still have a very large return.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Evaluation horizon | lookahead | misses downstream rewards | more sampling variance |
| Softmax temperature | policy randomness | premature concentration | near-uniform actions |

**Strengths**

- Separates choice from evaluation
- Provides a useful baseline

**Weaknesses**

- Depends on continuation policy
- Noisy values distort rankings

**Time and space.** For $n$ states and $m$ actions, centering a table uses $O(nm)$ time and space. A greedy choice scans $O(m)$ entries.

## 6. Experiment

Sweep the probability of taking action one. Check the weighted advantages in both states. Can one shared policy optimize each state?

<details>
<summary>Interpret the comparison</summary>

With first-action probability $p$, the two values are $2+4p$ and $5-4p$. Their maxima require $p=1$ and $p=0$ respectively. Allowing the policy to depend on the state removes the compromise.

</details>

## 7. Problem set

1. Does choosing only an action with positive current advantage improve the whole policy?
2. Find entry $(1,1)$ of **State values** by pairing the first row of **Action values** with the first column of **Shared policy**. Predict the output shape first.
3. Sweep the probability of taking action one. Check the weighted advantages in both states. Can one shared policy optimize each state?
4. How much does an improved policy gain? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/03_policy_value_functions.ipynb) · [Bellman Equations (optimality & expectation)](../notes/02_bellman_equations.md) · [Actor-Critic (A2C / A3C)](../notes/22_actor_critic.md)

Further reading · [CS229, Reinforcement Learning and Control](https://cs229.stanford.edu/notes2020spring/cs229-notes12.pdf)

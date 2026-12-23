# 05.1b · Bellman Equations (optimality & expectation)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/02_bellman_equations.md) · [Full lecture](../lectures/02_bellman_equations.md) · [Problem set](../notebooks/02_bellman_equations.ipynb)

## 1. How can one step account for an infinite future?

A courier chooses between a sure local fee and a route that might lead to more valuable jobs. Enumerating every route would create an infinite tree.

A Bellman equation expresses a state's value as immediate reward plus the discounted value of what comes next. Future subproblems recur. Storing one value for each state lets us reuse their solutions.

![current value V → average next values → add reward → average or maximize](../diagrams/02_bellman_equations.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $P_a,r_a$ | transition matrix and mean reward vector for action a |
| $P_\pi,r_\pi$ | averages under fixed policy pi |
| $V$ | column of state values |
| $I$ | identity matrix |
| $\gamma$ | discount below one |
| $T$ | optimal backup operator |

$$
V^\pi=r_\pi+\gamma P_\pi V^\pi,\qquad (I-\gamma P_\pi)V^\pi=r_\pi\tag{1}
$$

$$
V^*=TV^*,\qquad (TV)_i=\max_a [r_a(i)+\gamma(P_aV)_i]\tag{2}
$$

Write the return as $G_t=R_{t+1}+\gamma G_{t+1}$. First condition on the next state. Under a fixed policy the expected remaining return is its value there. Then condition on the sampled action. These two averages give the first equation. Choosing the best available action before the transition gives the second.

For vectors $u,v$, a maximum can change by no more than the largest change of an individual action score. Each transition row averages differences, hence

$$
\|Tu-Tv\|_\infty\le\gamma\max_{i,a}\sum_jP_a(i,j)|u_j-v_j|\le\gamma\|u-v\|_\infty.\tag{3}
$$

Repeated application converges to a unique fixed point. Value iteration applies $T$ repeatedly. Policy iteration instead solves the fixed-policy system, chooses a greedy action in each state and repeats. The improved policy's first backup dominates the old values. Monotonicity preserves this ordering until evaluation converges.

## 3. A worked example

Find entry $(1,1)$ of **Continuation** by pairing the first row of **Policy transition** with the first column of **State values**. Predict the output shape first.

![Policy transition times State values gives Continuation.](../diagrams/matrix/02_bellman_equations.svg)

$$
\begin{bmatrix}1/2&1/2\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\2\end{bmatrix}=\begin{bmatrix}3\\2\end{bmatrix}\tag{4}
$$

The first entry is $(1/2)(4) + (1/2)(2)=3$. The continuation is $(3,2)^\top$. With immediate rewards $(2.5,1)^\top$ and discount .5, the backup gives $(4,2)^\top$ again. This is an exact fixed point for that policy.

## 4. How large can the value error be if the maximum backup residual is small?

Let $e=\|V-TV\|_\infty$. Insert and subtract $TV$ between $V$ and $V^*$ and use contraction. This yields $\|V-V^*\|_\infty\le e+\gamma\|V-V^*\|_\infty$, so the error is at most $e/(1-\gamma)$. The same tolerance is less informative as the discount approaches one.

### Can we solve the example without iteration?

Under the first action the second state satisfies $v_2=1+.5v_2$, so $v_2=2$. State one then satisfies $v_1=2.5+.25v_1+.25v_2$, giving 4. Now allow a second action that stays put and pays 1 or 1.5 respectively.

$$
Q_{\rm stay}=(1+.5\cdot4,\ 1.5+.5\cdot2)^\top=(3,2.5)^\top.\tag{5}
$$

Only state two improves. Re-evaluate to get $v_2=3$ and $v_1=(2.5+.25\cdot3)/.75=13/3$. The unused stay action at state one now gives $19/6$, and the original action at state two gives 2.5. Neither beats the current policy, proving optimality.

## 5. From the equations to a decision

1. Initialize one value per state.
2. Back up each action using the transition probabilities.
3. Average actions for policy evaluation or maximize for control and repeat.

**Conditions.** Use bounded rewards and a discounted finite model. Undiscounted tasks need additional termination conditions.

**Failure mode.** Taking a maximum after seeing the random next state gives the agent information it did not have when acting.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Discount | future importance | short sight | slower contraction |
| Residual tolerance | stopping criterion | extra iterations | inaccurate values |

**Strengths**

- Global convergence in discounted tables
- Computable error bound

**Weaknesses**

- Requires a model
- Costly in large spaces

**Time and space.** For $n$ states and $m$ actions a dense sweep costs $O(mn^2)$ time and model space. A direct policy solve costs $O(n^3)$. A cached policy lookup costs $O(1)$.

## 6. Experiment

Implement value iteration and policy iteration on two actions. Do they agree? Trace the value error against the residual bound.

<details>
<summary>Interpret the comparison</summary>

The second action pays 1.5 forever in state two. Improving that state also changes the first state's value even when its action stays the same.

</details>

## 7. Problem set

1. How large can the value error be if the maximum backup residual is small?
2. Find entry $(1,1)$ of **Continuation** by pairing the first row of **Policy transition** with the first column of **State values**. Predict the output shape first.
3. Implement value iteration and policy iteration on two actions. Do they agree? Trace the value error against the residual bound.
4. Can we solve the example without iteration? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/02_bellman_equations.ipynb) · [Policy vs Value Functions (V★, Q★, A★)](../notes/03_policy_value_functions.md) · [Q-Learning](../notes/11_q_learning.md)

Further reading · [CS229, Reinforcement Learning and Control](https://cs229.stanford.edu/notes2020spring/cs229-notes12.pdf)

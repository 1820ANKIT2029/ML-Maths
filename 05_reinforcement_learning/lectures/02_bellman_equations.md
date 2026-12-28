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
| $\gamma$ | discount with $0\le\gamma<1$ |
| $T$ | optimal backup operator |

Assume finite state and action sets, bounded rewards and stationary transition laws. Let $P_a(i,j)$ be the probability of reaching $j$ from $i$ after action $a$. Each row sums to one, including any absorbing terminal state with zero future rewards. Let $r_a(i)$ be the expected immediate reward for that state and action.

Split the return as $G_t=R_{t+1}+\gamma G_{t+1}$. Given the next state, the expected remaining return under a stationary Markov policy $\pi$ is its value at that state. Averaging first over the transition, then over the sampled action, gives

$$
V^\pi_i=\sum_a\pi(a\mid i)\left[r_a(i)+\gamma\sum_j P_a(i,j)V^\pi_j\right].
$$

Collect the action averages row by row in $r_\pi$ and $P_\pi$. Define $T_\pi v=r_\pi+\gamma P_\pi v$. A fixed point of this operator is a value estimate that agrees with its own backup.

$$
V^\pi=r_\pi+\gamma P_\pi V^\pi,\qquad (I-\gamma P_\pi)V^\pi=r_\pi\tag{1}
$$

For optimal control, the agent must choose its action **before** observing the random transition. Maximizing the expected action scores yields

$$
V^*=TV^*,\qquad (TV)_i=\max_a [r_a(i)+\gamma(P_aV)_i]\tag{2}
$$

### Why maximization preserves a contraction

Write $\lVert v\rVert_\infty=\max_i |v_i|$. At a fixed state $i$, let $a_u$ maximize the action score $q_a(u)=r_a(i)+\gamma\sum_jP_a(i,j)u_j$. The maximizing action under $v$ might change. Evaluating that same action $a_u$ under $v$ gives a lower bound on the new maximum.

$$
\begin{aligned}
(Tu)_i-(Tv)_i
&=q_{a_u}(u)-\max_a q_a(v)\\
&\le q_{a_u}(u)-q_{a_u}(v)\\
&=\gamma\sum_jP_{a_u}(i,j)(u_j-v_j).
\end{aligned}
$$

Swap $u,v$ for the opposite direction. Since the probabilities are nonnegative and sum to one, a weighted average of absolute differences is at most their maximum. Taking the largest difference across states gives

$$
\|Tu-Tv\|_\infty\le\gamma\max_{i,a}\sum_jP_a(i,j)|u_j-v_j|\le\gamma\|u-v\|_\infty.\tag{3}
$$

### Why iteration converges and the limit is optimal

Start with any finite vector $v_0$ and set $v_{k+1}=Tv_k$. Each consecutive gap shrinks by at least the factor in (3). For any positive $m$ the triangle inequality gives

$$
\lVert v_{k+m}-v_k\rVert_\infty
\le \sum_{j=k}^{k+m-1}\gamma^j\lVert v_1-v_0\rVert_\infty
\le \frac{\gamma^k}{1-\gamma}\lVert v_1-v_0\rVert_\infty.
$$

The right side vanishes uniformly over $m$, so each real coordinate converges. By (3), $T$ is continuous and the limit $v$ satisfies $Tv=v$. Two fixed points would have distance $d\le\gamma d$, forcing $d=0$. The same argument works for $T_\pi$ because averaging over actions also preserves the bound.

Choose a greedy policy $\mu$ at $v$. Then $T_\mu v=Tv=v$, so $V^\mu=v$. Every action has expected reward plus discounted continuation at most $v_i$. Applying that inequality over $k$ successive steps under any policy bounds its expected partial return plus $\gamma^k E[v(S_k)]$ by the starting value. The last term vanishes as $k$ grows. Hence no policy can beat $\mu$.

**Policy iteration** evaluates the current policy by solving (1), then chooses a policy greedy at those values. Its first backup is at least as good in every state. Nonnegative transition probabilities preserve this ordering all the way to the new fixed point. Starting from a deterministic policy, keep the previous action on exact ties. Each policy change then improves at least one state strictly on the first backup, and later backups preserve that gain. Since no policy can recur and there are finitely many deterministic policies, iteration stops at a policy whose value satisfies $TV^\pi=V^\pi$.

### What breaks without discounting?

At $\gamma=1$, equation (3) permits equality of distances. In a one-state self-loop with zero reward, $Tv=v$ for every scalar $v$. The actual return is zero, but the equation alone no longer identifies it. With reward $+1$, $Tv=1+v$ and the iterates diverge. A finite horizon with specified terminal values can instead be solved by backward induction. See [discounting](06_discount_factor.md) for the tail bound used in continuing tasks.

## 3. A worked example

First check whether $(4,2)^\top$ is consistent with a particular policy. Then ask whether a different action improves it. The picture computes only the expected continuation, before rewards and discounting.

![Policy transition times State values gives Continuation.](../diagrams/matrix/02_bellman_equations.svg)

$$
\begin{bmatrix}1/2&1/2\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\2\end{bmatrix}=\begin{bmatrix}3\\2\end{bmatrix}\tag{4}
$$

The first entry is $(1/2)(4) + (1/2)(2)=3$. The continuation is $(3,2)^\top$. With immediate rewards $(2.5,1)^\top$ and discount .5, the backup gives $(4,2)^\top$ again. This is an exact fixed point for that policy.

## 4. How large can the value error be if the maximum backup residual is small?

Let $e=\|V-TV\|_\infty$. Insert and subtract $TV$ between $V$ and $V^*$ and use contraction. This yields $\|V-V^*\|_\infty\le e+\gamma\|V-V^*\|_\infty$, so the error is at most $e/(1-\gamma)$. For example, a residual of $0.01$ certifies an error no greater than $0.02$ at $\gamma=0.5$ but only $1$ at $\gamma=0.99$. This bound assumes an exact backup in the specified model. Sampling noise and model error need their own analysis.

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

1. Add a reward of $0.3$ to every transition of a continuing task with $\gamma=0.9$. Prove how the optimal values shift. What happens to the set of greedy actions?
2. Set $\gamma=1$ and fix a terminal value of zero. Suppose every action in each nonterminal state reaches the terminal state with probability at least $0.2$. Prove a contraction on the nonterminal coordinates alone and obtain a residual bound.
3. Return to the two-action example. Replace the reward 1 for staying in state one by a variable $c$. Find the first value of $c$ at which staying there is optimal. Test both sides of the threshold with value iteration.
4. A simulator estimates each backup with absolute error at most $0.005$ simultaneously across states. For $\gamma=0.95$ and a measured residual of $0.002$, what value-error guarantee survives? Explain why a bound on the average sampling error alone would be weaker.

[Work through the calculations](../notebooks/02_bellman_equations.ipynb) · [Policy vs Value Functions (V★, Q★, A★)](../notes/03_policy_value_functions.md) · [Q-Learning](../notes/11_q_learning.md)

Further reading · [CS229, Reinforcement Learning and Control](https://cs229.stanford.edu/notes2020spring/cs229-notes12.pdf)

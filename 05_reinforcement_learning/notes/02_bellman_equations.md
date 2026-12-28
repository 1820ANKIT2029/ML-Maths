# 05.1b · Bellman Equations (optimality & expectation)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/02_bellman_equations.md) · [Full lecture](../lectures/02_bellman_equations.md) · [Problem set](../notebooks/02_bellman_equations.ipynb)

### 1. The Big Picture (What & Why)

**How can one step account for an infinite future?**

A courier chooses between a sure local fee and a route that might lead to more valuable jobs. Enumerating every route would create an infinite tree.

- **What is it?** A Bellman equation expresses a state's value as immediate reward plus the discounted value of what comes next.
- **Why use it?** Future subproblems recur. Storing one value for each state lets us reuse their solutions.
- **Real-world analogy.** A relay runner hands the unfinished race to the next runner.
- **Best used for.** Evaluating a fixed policy and finding optimal decisions in known finite models.

### 2. How It Works (Intuition & Algorithm)

1. Initialize one value per state.
2. Back up each action using the transition probabilities.
3. Average actions for policy evaluation or maximize for control and repeat.

### 3. Visual / Diagram

~~~text
current value V
   |
   +--> average next values
   |
   +--> add reward
   |
   +--> average or maximize
~~~

![current value V → average next values → add reward → average or maximize](../diagrams/02_bellman_equations.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $P_a,r_a$ | transition matrix and mean reward vector for action a |
| $P_\pi,r_\pi$ | averages under fixed policy pi |
| $V$ | column of state values |
| $I$ | identity matrix |
| $\gamma$ | discount with $0\le\gamma<1$ |
| $T$ | optimal backup operator |

$$
V^\pi=r_\pi+\gamma P_\pi V^\pi,\qquad (I-\gamma P_\pi)V^\pi=r_\pi\tag{1}
$$

$$
V^*=TV^*,\qquad (TV)_i=\max_a [r_a(i)+\gamma(P_aV)_i]\tag{2}
$$

Write the return as $G_t=R_{t+1}+\gamma G_{t+1}$. First condition on the next state. Under a fixed policy the expected remaining return is its value there. Then condition on the sampled action. These two averages give the first equation. Choosing the best available action before the transition gives the second.

At a state $i$, let $q_a(v)=r_a(i)+\gamma(P_av)_i$. If $a$ maximizes the score at $u$, then $(Tu)_i-(Tv)_i\le q_a(u)-q_a(v)$ since $(Tv)_i\ge q_a(v)$. Swapping $u,v$ gives the other direction. Each transition row averages differences, hence

$$
\|Tu-Tv\|_\infty\le\gamma\max_{i,a}\sum_jP_a(i,j)|u_j-v_j|\le\gamma\|u-v\|_\infty.\tag{3}
$$

For value iteration $v_{k+1}=Tv_k$, consecutive differences are bounded by $\gamma^k\|v_1-v_0\|_\infty$. Summing this geometric tail shows that the sequence is Cauchy, so it converges. Continuity makes the limit a fixed point. Two fixed points have distance $d\le\gamma d$, hence coincide. Policy iteration instead solves the fixed-policy system, chooses a greedy action in each state and repeats. The improved policy's first backup dominates the old values. Monotonicity preserves this ordering until evaluation converges. Keep the previous action on ties. A policy change then strictly improves at least one state, so among finitely many deterministic policies none can recur. At termination the value satisfies the optimal backup equation.

#### Worked example

Find entry $(1,1)$ of **Continuation** by pairing the first row of **Policy transition** with the first column of **State values**. Predict the output shape first.

![Policy transition times State values gives Continuation.](../diagrams/matrix/02_bellman_equations.svg)

$$
\begin{bmatrix}1/2&1/2\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\2\end{bmatrix}=\begin{bmatrix}3\\2\end{bmatrix}\tag{4}
$$

The first entry is $(1/2)(4) + (1/2)(2)=3$. The continuation is $(3,2)^\top$. With immediate rewards $(2.5,1)^\top$ and discount .5, the backup gives $(4,2)^\top$ again. This is an exact fixed point for that policy.

**Key assumptions.** Use bounded rewards and a discounted finite model. Undiscounted tasks need additional termination conditions.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Implement value iteration and policy iteration on two actions. Do they agree? Trace the value error against the residual bound.

**Sanity check.** The second action pays 1.5 forever in state two. Improving that state also changes the first state's value even when its action stays the same.

[Open the problem set](../notebooks/02_bellman_equations.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Taking a maximum after seeing the random next state gives the agent information it did not have when acting.

**Self-test.** How large can the value error be if the maximum backup residual is small?

<details>
<summary>Worked solution</summary>

Let $e=\|V-TV\|_\infty$. Insert and subtract $TV$ between $V$ and $V^*$ and use contraction. This yields $\|V-V^*\|_\infty\le e+\gamma\|V-V^*\|_\infty$, so the error is at most $e/(1-\gamma)$. The same tolerance is less informative as the discount approaches one.

</details>

**Related topics.** [Policy vs Value Functions (V★, Q★, A★)](../notes/03_policy_value_functions.md) · [Q-Learning](../notes/11_q_learning.md)

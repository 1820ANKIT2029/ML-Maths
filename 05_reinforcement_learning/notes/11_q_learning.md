# 05.2a · Q-Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/11_q_learning.md) · [Full lecture](../lectures/11_q_learning.md) · [Problem set](../notebooks/11_q_learning.ipynb)

### 1. The Big Picture (What & Why)

**Can a learner explore while estimating the return of greedy decisions?**

At a fork, stopping pays one. Continuing pays zero now and leads to a choice between two and minus four. A learner may try the bad exit even after finding the good one.

- **What is it?** Q-learning revises the value of a selected action using the best estimated next action.
- **Why use it?** It can learn a greedy target policy from experience collected by another behavior policy.
- **Real-world analogy.** Inspect several routes while recording the best onward connection.
- **Best used for.** Small discrete control problems with repeated state-action visits.

### 2. How It Works (Intuition & Algorithm)

1. Take an exploratory action and record reward and successor.
2. Use the greedy successor value unless the transition terminates.
3. Move the chosen entry toward that target.

### 3. Visual / Diagram

~~~text
sample transition
   |
   +--> maximize next row
   |
   +--> form TD error
   |
   +--> update one entry
~~~

![sample transition → maximize next row → form TD error → update one entry](../diagrams/11_q_learning.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Q$ | n by m state-action table |
| $r,s'$ | sample reward and successor |
| $d$ | one for true termination |
| $\gamma,\alpha$ | discount and learning rate |
| $e_s,e_a$ | state and action unit columns |

$$
y=r+\gamma(1-d)\max_b Q(s',b)\tag{1}
$$

$$
Q^+=Q+\alpha[y-Q(s,a)]e_s e_a^\top\tag{2}
$$

Condition on the current table and selected pair. If $p(r,s',d\mid s,a)$ is the transition law, the conditional mean target is $(TQ)(s,a)=\sum_{r,s',d}p(r,s',d\mid s,a)[r+\gamma(1-d)\max_b Q(s',b)]$, using an integral for continuous rewards. This is the optimal Bellman backup. Holding it fixed, differentiating half the squared error gives $Q(s,a)-y$. The outer product places the correction in just one cell.

The policy producing samples may choose a different successor action. The tabular Q-learning convergence theorem assumes a finite stationary model, bounded rewards, $0\le\gamma<1$, infinitely many visits to each pair and per-pair gains in $(0,1]$ chosen before the fresh transition with divergent sum and summable squares. Under these conditions the estimates converge to optimal values almost surely.

#### Worked example

Find entry $(1,1)$ of **Table change** by pairing the first row of **Selected state** with the first column of **Action correction**. Predict the output shape first.

![Selected state times Action correction gives Table change.](../diagrams/matrix/11_q_learning.svg)

$$
\begin{bmatrix}1\\0\end{bmatrix}\quad\times\quad\begin{bmatrix}0&9/5\end{bmatrix}=\begin{bmatrix}0&9/5\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0)=0$. The first action stays unchanged. Entry (1,2) is 1.8. A terminal reward of 2 can first make the next state’s best estimate 2. Discounting at .9 then moves a zero estimate of continuing to 1.8 with step size one.

**Key assumptions.** State indices must preserve the Markov property. Keep exploring every reachable action.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Step size | update magnitude | slow learning | noisy oscillations |
| Epsilon | random actions | poor coverage | costly behavior |

**Strengths**

- Simple table
- Off-policy learning

**Weaknesses**

- Needs coverage
- Maximization bias

**Time and space.** An update and a greedy decision each cost $O(m)$ for $m$ actions. Storage is $O(nm)$ for $n$ states.

### 6. Practical Checks & Companion Notebook

**Experiment.** Train on the two-step fork using random behavior. Compare the learned continue value with the exact optimal target.

**Sanity check.** A bad exploratory exit lowers realized reward without changing the greedy target once both exits are known.

[Open the problem set](../notebooks/11_q_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Masking every timeout as a terminal can erase future rewards. Mask only genuine termination when a time limit truncates a continuing task.

**Self-test.** Why is taking a maximum of expected values different from expecting the maximum of random outcomes?

<details>
<summary>Worked solution</summary>

Suppose each of two actions pays 2 in one of two equally likely worlds and 0 in the other, with opposite winners. Each expected payoff is 1, while selecting after observing the world yields 2. The backup maximizes learned conditional values at the observed successor.

</details>

**Related topics.** [SARSA](../notes/12_sarsa.md) · [Double Q-Learning](../notes/13_double_q_learning.md)

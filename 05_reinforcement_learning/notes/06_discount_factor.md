# 05.1f · Discount Factor (gamma)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/06_discount_factor.md) · [Full lecture](../lectures/06_discount_factor.md) · [Problem set](../notebooks/06_discount_factor.ipynb)

### 1. The Big Picture (What & Why)

**How long is the future worth waiting for?**

A courier can collect four credits immediately or six after two periods. Cash totals alone leave the choice unresolved.

- **What is it?** The discount multiplies a reward by a smaller weight for every extra delay.
- **Why use it?** It makes bounded continuing rewards summable and declares a preference over timing.
- **Real-world analogy.** A delayed payment is worth less today.
- **Best used for.** Continuing control and explicit short-versus-long trade-offs.

### 2. How It Works (Intuition & Algorithm)

1. Choose the duration of a step.
2. Weight a reward delayed by k steps by the kth power.
3. Sum and compare across candidate policies.

### 3. Visual / Diagram

~~~text
future rewards
   |
   +--> powers of gamma
   |
   +--> weighted sum
   |
   +--> compare plans
~~~

![future rewards → powers of gamma → weighted sum → compare plans](../diagrams/06_discount_factor.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\gamma$ | one-step discount |
| $T$ | reward count |
| $R$ | reward column |
| $P_\pi$ | fixed-policy transition matrix |
| $r_\pi$ | expected reward column |

$$
G_0^{(T)}=[1,\gamma,\ldots,\gamma^{T-1}]R\tag{1}
$$

$$
V^\pi=\sum_{k\ge0}\gamma^kP_\pi^k r_\pi=(I-\gamma P_\pi)^{-1}r_\pi\tag{2}
$$

Multiply the first $T$ terms by $I-\gamma P_\pi$. All middle powers cancel, leaving $[I-(\gamma P_\pi)^T]r_\pi$ where the superscript $T$ denotes a power. A stochastic matrix cannot increase the largest absolute component, so the final term vanishes for $0\le\gamma<1$.

Write $G_0^{(T)}$ for the finite sum above and $G_0$ for the infinite return when it exists. For rewards of magnitude at most $B$ and $0\le\gamma<1$, the omitted payments start at delay $T$. Apply the triangle inequality and sum the geometric series to obtain

$$
|G_0-G_0^{(T)}|\le\sum_{k=T}^\infty\gamma^k|R_{k+1}|\le B\gamma^T/(1-\gamma).\tag{3}
$$

Thus $1/(1-\gamma)$ is the total weight of unit rewards, not a strict cutoff.

#### Worked example

Find entry $(1,1)$ of **Return** by pairing the first row of **Weights** with the first column of **Delayed rewards**. Predict the output shape first.

![Weights times Delayed rewards gives Return.](../diagrams/matrix/06_discount_factor.svg)

$$
\begin{bmatrix}1&4/5&16/25\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\0\\6\end{bmatrix}=\begin{bmatrix}96/25\end{bmatrix}\tag{4}
$$

The first entry is $(1)(0) + (4/5)(0) + (16/25)(6)=96/25$. At .8 the delayed value is 3.84. Four now wins. Waiting wins exactly when $6\gamma^2>4$, so the threshold is $\sqrt{4/6}$. The finite comparison still makes sense at $\gamma=1$.

**Key assumptions.** Compare rewards expressed per consistent time interval.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Gamma | future weight | short sight | large target scale |
| Truncation length | tail included | biased return | simulation cost |

**Strengths**

- Controls tail error
- Simple recurrence

**Weaknesses**

- Sensitive to time units
- Can undervalue delayed outcomes

**Time and space.** A backward return scan costs $O(T)$ time and constant extra space for one total. Comparing $m$ precomputed action values costs $O(m)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Plot both plans across discounts. Locate the first grid point at which waiting wins and compare with the analytical threshold.

**Sanity check.** Distinguish the finite two-step delay from the infinite geometric sum.

[Open the problem set](../notebooks/06_discount_factor.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Changing the discount can change the task's optimal policy.

**Self-test.** How should the discount change if a step now lasts half as long?

<details>
<summary>Worked solution</summary>

Two new steps should discount a delayed payment by the same factor as one old step. Solve $\gamma_{\rm new}^2=\gamma_{\rm old}$. A continuous reward rate must also be converted to the new step duration.

</details>

**Related topics.** [Bellman Equations (optimality & expectation)](../notes/02_bellman_equations.md) · [Reward Shaping & Potential-Based Shaping](../notes/05_reward_shaping.md)

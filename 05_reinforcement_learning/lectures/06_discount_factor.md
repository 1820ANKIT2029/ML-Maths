# 05.1f · Discount Factor (gamma)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/06_discount_factor.md) · [Full lecture](../lectures/06_discount_factor.md) · [Problem set](../notebooks/06_discount_factor.ipynb)

## 1. How long is the future worth waiting for?

A courier can collect four credits immediately or six after two periods. Cash totals alone leave the choice unresolved.

The discount multiplies a reward by a smaller weight for every extra delay. It makes bounded continuing rewards summable and declares a preference over timing.

![future rewards → powers of gamma → weighted sum → compare plans](../diagrams/06_discount_factor.svg)

## 2. Mathematical formulation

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

## 3. A worked example

Find entry $(1,1)$ of **Return** by pairing the first row of **Weights** with the first column of **Delayed rewards**. Predict the output shape first.

![Weights times Delayed rewards gives Return.](../diagrams/matrix/06_discount_factor.svg)

$$
\begin{bmatrix}1&4/5&16/25\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\0\\6\end{bmatrix}=\begin{bmatrix}96/25\end{bmatrix}\tag{4}
$$

The first entry is $(1)(0) + (4/5)(0) + (16/25)(6)=96/25$. At .8 the delayed value is 3.84. Four now wins. Waiting wins exactly when $6\gamma^2>4$, so the threshold is $\sqrt{4/6}$. The finite comparison still makes sense at $\gamma=1$.

## 4. How should the discount change if a step now lasts half as long?

Two new steps should discount a delayed payment by the same factor as one old step. Solve $\gamma_{\rm new}^2=\gamma_{\rm old}$. A continuous reward rate must also be converted to the new step duration.

### Which reward times matter most?

Normalize the discount weights by $1-\gamma$. The result is a probability law on nonnegative delays. Differentiate the geometric series and multiply by $\gamma(1-\gamma)$.

$$
P(K=k)=(1-\gamma)\gamma^k,\quad E[K]=(1-\gamma)\sum_{k\ge0}k\gamma^k=\frac{\gamma}{1-\gamma}.\tag{5}
$$

At .9 the average delay is nine steps, although the sum of unnormalized weights is ten. The fraction of weight at delays of ten or more is $.9^{10}$, still about 35 percent.

## 5. From the equations to a decision

1. Choose the duration of a step.
2. Weight a reward delayed by k steps by the kth power.
3. Sum and compare across candidate policies.

**Conditions.** Compare rewards expressed per consistent time interval.

**Failure mode.** Changing the discount can change the task's optimal policy.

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

## 6. Experiment

Plot both plans across discounts. Locate the first grid point at which waiting wins and compare with the analytical threshold.

<details>
<summary>Interpret the comparison</summary>

Distinguish the finite two-step delay from the infinite geometric sum.

</details>

## 7. Problem set

1. How should the discount change if a step now lasts half as long?
2. Find entry $(1,1)$ of **Return** by pairing the first row of **Weights** with the first column of **Delayed rewards**. Predict the output shape first.
3. Plot both plans across discounts. Locate the first grid point at which waiting wins and compare with the analytical threshold.
4. Which reward times matter most? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/06_discount_factor.ipynb) · [Bellman Equations (optimality & expectation)](../notes/02_bellman_equations.md) · [Reward Shaping & Potential-Based Shaping](../notes/05_reward_shaping.md)

Further reading · [CS229, Reinforcement Learning and Control](https://cs229.stanford.edu/notes2020spring/cs229-notes12.pdf)

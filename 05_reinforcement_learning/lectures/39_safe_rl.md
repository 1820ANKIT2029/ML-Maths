# 05.5e · Safe RL

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/39_safe_rl.md) · [Full lecture](../lectures/39_safe_rl.md) · [Problem set](../notebooks/39_safe_rl.ipynb)

## 1. Does meeting an average budget rule out individual violations?

A simulated scheduler can finish more jobs by using an expensive resource. Its designer requires a separate accounting of resource consumption.

Safe reinforcement learning studies how to improve reward while satisfying explicit constraints on behavior. Combining everything into one fixed reward penalty can hide whether a cost budget was actually met.

![policy → reward and cost → compare with budget → adjust multiplier](../diagrams/39_safe_rl.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $J_R,J_C$ | expected discounted reward and cost |
| $b$ | cost budget |
| $\lambda$ | nonnegative multiplier |
| $x$ | unnormalized discounted state-action visits |
| $r,c$ | reward and cost vectors |

$$
J_R=r^\top x,\quad J_C=c^\top x,\quad\max_\pi J_R(\pi)\ \text{subject to}\ J_C(\pi)\le b\tag{1}
$$

$$
L=J_R-\lambda(J_C-b),\qquad\lambda^+=[\lambda+\eta(J_C-b)]_+\tag{2}
$$

Each visit weight is $x_{sa}=\sum_{t\ge0}\gamma^t P_\pi(S_t=s,A_t=a)$. Summing expected per-step contributions gives the dot products. Maximize the Lagrangian in policy parameters and minimize it in the multiplier. Projected descent in $\lambda$ gives the displayed update, where $\eta$ is a positive step and brackets truncate negative results to zero.

This criterion constrains an expectation under a specified start distribution. It provides neither a per-trajectory limit nor a guarantee during learning. Evaluate violation frequency and severity separately.

## 3. A worked example

Find entry $(1,1)$ of **Expected totals** by pairing the first row of **Reward and cost** with the first column of **Decision mixture**. Predict the output shape first.

![Reward and cost times Decision mixture gives Expected totals.](../diagrams/matrix/39_safe_rl.svg)

$$
\begin{bmatrix}1&5\\0&4\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}2\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3/4) + (5)(1/4)=2$. Choosing the expensive action with probability .25 yields reward 2 and expected cost 1. One in four trials still costs 4.

## 4. Can a randomized policy outperform every feasible deterministic one here?

For expensive-action probability $p$, expected reward is $1+4p$ and cost is $4p$. Budget one permits $p\le.25$. The best mixture earns 2. The only feasible deterministic choice earns 1.

### Which multiplier supports the optimal randomized solution?

The one-step Lagrangian for expensive-action probability $p$ and budget one is $1+4p-\lambda(4p-1)$. The coefficient of $p$ changes sign at one.

$$
\max_{0\le p\le1} L=\begin{cases}5-3\lambda&0\le\lambda\le1\\1+\lambda&\lambda\ge1.\end{cases}\tag{4}
$$

The minimum dual value is 2 at $\lambda=1$. Every mixture ties in the inner objective there. Returning an arbitrary tied action can still violate the budget. Recover the primal mixture using its cost constraint.

## 5. From the equations to a decision

1. Define reward and cost returns separately.
2. Improve the policy using a cost multiplier.
3. Increase the multiplier when expected spending exceeds the budget.

**Conditions.** Use consistent units for the budget and return. The exercise is a mathematical simulation only.

**Failure mode.** Expected cost and worst-case cost answer different questions.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Multiplier rate | constraint response | slow correction | oscillation |
| Budget | allowed cost | infeasible task | weak restriction |

**Strengths**

- Explicit trade-off
- Separate cost reporting

**Weaknesses**

- No pathwise guarantee
- Hard exploration constraints

**Time and space.** With $M$ occupancy entries, scoring reward and cost takes $O(M)$ time and storage. The scalar dual update is constant time. Acting uses the learned policy.

## 6. Experiment

Sweep a one-step mixture. Plot expected cost, reward and the fraction of individual decisions exceeding the budget. Find the best feasible mixture.

<details>
<summary>Interpret the comparison</summary>

The optimal expected-cost solution can still exceed the budget on individual draws. The violation probability here is exactly the probability of choosing action two.

</details>

## 7. Problem set

1. Can a randomized policy outperform every feasible deterministic one here?
2. Find entry $(1,1)$ of **Expected totals** by pairing the first row of **Reward and cost** with the first column of **Decision mixture**. Predict the output shape first.
3. Sweep a one-step mixture. Plot expected cost, reward and the fraction of individual decisions exceeding the budget. Find the best feasible mixture.
4. Which multiplier supports the optimal randomized solution? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/39_safe_rl.ipynb) · [Policy vs Value Functions (V★, Q★, A★)](../notes/03_policy_value_functions.md) · [Trust Region Policy Optimization (TRPO)](../notes/24_trpo.md)

Further reading · [Research paper](https://arxiv.org/abs/1705.10528)

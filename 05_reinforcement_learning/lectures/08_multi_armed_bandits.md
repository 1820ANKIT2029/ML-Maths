# 05.1h · Multi-Armed Bandits (stationary & non-stationary)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/08_multi_armed_bandits.md) · [Full lecture](../lectures/08_multi_armed_bandits.md) · [Problem set](../notebooks/08_multi_armed_bandits.ipynb)

## 1. When should a learner forget old rewards?

A once reliable machine begins producing defects halfway through a shift. Thousands of earlier successes make the lifetime average slow to react.

A bandit learns arm rewards by choosing one option per round and observing only its payoff. Stationary averages estimate constant means well. A recency-weighted estimate adapts when those means move.

![choose arm → observe payoff → compute error → update that arm](../diagrams/08_multi_armed_bandits.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $q_t$ | K-vector of estimates |
| $e_a$ | indicator column of chosen arm |
| $R_t$ | observed payoff |
| $\alpha$ | step size |
| $N_t(a)$ | number of pulls through round t |

$$
q_{t+1}=q_t+\alpha e_a(R_t-e_a^\top q_t)\tag{1}
$$

$$
\min_q E[(R-q)^2\mid a],\qquad q^*(a)=E[R\mid a]\tag{2}
$$

For a finite second moment, expand the expected loss as $E[R^2\mid a]-2qE[R\mid a]+q^2$. Its derivative vanishes at the conditional mean and its second derivative is 2. A sample update follows the negative gradient of half the squared loss. For pull $k$ of this arm and gain $1/k$, multiplying the update by $k$ gives $kq_k=(k-1)q_{k-1}+R_k$. Iterating leaves $kq_k=\sum_{j=1}^k R_j$. For a constant gain unroll $k$ updates to the same arm.

$$
q_k=(1-\alpha)^k q_0+\alpha\sum_{j=1}^k(1-\alpha)^{k-j}R_j.\tag{3}
$$

An older observation loses the same fraction of its remaining weight at each new pull.

## 3. A worked example

Find entry $(1,1)$ of **Estimate** by pairing the first row of **Recent weights** with the first column of **Initial and rewards**. Predict the output shape first.

![Recent weights times Initial and rewards gives Estimate.](../diagrams/matrix/08_multi_armed_bandits.svg)

$$
\begin{bmatrix}1/4&1/4&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\0\end{bmatrix}=\begin{bmatrix}1/4\end{bmatrix}\tag{4}
$$

The first entry is $(1/4)(0) + (1/4)(1) + (1/2)(0)=1/4$. At gain .5 the first reward raises the estimate to .5 and the second lowers it to .25. The initial weight is still .25.

## 4. How many pulls halve the influence of an observation?

Solve $(1-\alpha)^k=1/2$ to get $k=\log(.5)/\log(1-\alpha)$ for a gain strictly between zero and one. Round up for the first integer count with at most half the weight. Count pulls of that arm, which may be widely separated in real time.

### What noise remains after many pulls?

For independent rewards with constant variance $\sigma^2$, let $v_k$ be the estimate variance after $k$ observations. The old estimate and fresh reward are independent, so the cross covariance is zero.

$$
v_{k+1}=(1-\alpha)^2v_k+\alpha^2\sigma^2,\qquad v_\infty=\frac{\alpha}{2-\alpha}\sigma^2.\tag{5}
$$

For $0<\alpha\le1$, the fixed point solves $[1-(1-\alpha)^2]v_\infty=\alpha^2\sigma^2$. Subtracting that equation gives $v_k-v_\infty=(1-\alpha)^{2k}(v_0-v_\infty)\to0$. A fixed gain of .1 leaves one nineteenth of the original variance. Smaller gains suppress noise but preserve pre-change information longer.

## 5. From the equations to a decision

1. Maintain one estimate and count per arm.
2. Select an arm and observe only its reward.
3. Update using either the reciprocal count or a constant gain.

**Conditions.** Interpret the mean as a local target if conditions drift.

**Failure mode.** An unvisited arm's stored estimate cannot track changes.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Gain | memory | slow adaptation | noisy estimate |
| Exploration rate | revisits | misses changes | low immediate payoff |

**Strengths**

- Cheap online update
- Adapts to drift

**Weaknesses**

- Limited feedback
- No delayed credit

**Time and space.** For $K$ arms store $O(K)$ entries. Each update is constant time and finding the largest estimate costs $O(K)$.

## 6. Experiment

Force repeated visits to one arm whose success rate changes from .8 to .2. Compare two estimators on identical outcomes across 200 streams.

<details>
<summary>Interpret the comparison</summary>

This isolates tracking from arm selection. The constant gain responds faster but has a larger steady noise floor.

</details>

## 7. Problem set

1. How many pulls halve the influence of an observation?
2. Find entry $(1,1)$ of **Estimate** by pairing the first row of **Recent weights** with the first column of **Initial and rewards**. Predict the output shape first.
3. Force repeated visits to one arm whose success rate changes from .8 to .2. Compare two estimators on identical outcomes across 200 streams.
4. What noise remains after many pulls? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/08_multi_armed_bandits.ipynb) · [Exploration vs Exploitation (epsilon-greedy, UCB, Thompson Sampling)](../notes/04_exploration_exploitation.md) · [Contextual Bandits](../notes/09_contextual_bandits.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)

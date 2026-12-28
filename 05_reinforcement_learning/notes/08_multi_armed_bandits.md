# 05.1h · Multi-Armed Bandits (stationary & non-stationary)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/08_multi_armed_bandits.md) · [Full lecture](../lectures/08_multi_armed_bandits.md) · [Problem set](../notebooks/08_multi_armed_bandits.ipynb)

### 1. The Big Picture (What & Why)

**When should a learner forget old rewards?**

A once reliable machine begins producing defects halfway through a shift. Thousands of earlier successes make the lifetime average slow to react.

- **What is it?** A bandit learns arm rewards by choosing one option per round and observing only its payoff.
- **Why use it?** Stationary averages estimate constant means well. A recency-weighted estimate adapts when those means move.
- **Real-world analogy.** Compare a career batting average with recent form.
- **Best used for.** Repeated allocation without action-dependent future states.

### 2. How It Works (Intuition & Algorithm)

1. Maintain one estimate and count per arm.
2. Select an arm and observe only its reward.
3. Update using either the reciprocal count or a constant gain.

### 3. Visual / Diagram

~~~text
choose arm
   |
   +--> observe payoff
   |
   +--> compute error
   |
   +--> update that arm
~~~

![choose arm → observe payoff → compute error → update that arm](../diagrams/08_multi_armed_bandits.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Estimate** by pairing the first row of **Recent weights** with the first column of **Initial and rewards**. Predict the output shape first.

![Recent weights times Initial and rewards gives Estimate.](../diagrams/matrix/08_multi_armed_bandits.svg)

$$
\begin{bmatrix}1/4&1/4&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\0\end{bmatrix}=\begin{bmatrix}1/4\end{bmatrix}\tag{4}
$$

The first entry is $(1/4)(0) + (1/4)(1) + (1/2)(0)=1/4$. At gain .5 the first reward raises the estimate to .5 and the second lowers it to .25. The initial weight is still .25.

**Key assumptions.** Interpret the mean as a local target if conditions drift.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Force repeated visits to one arm whose success rate changes from .8 to .2. Compare two estimators on identical outcomes across 200 streams.

**Sanity check.** This isolates tracking from arm selection. The constant gain responds faster but has a larger steady noise floor.

[Open the problem set](../notebooks/08_multi_armed_bandits.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** An unvisited arm's stored estimate cannot track changes.

**Self-test.** How many pulls halve the influence of an observation?

<details>
<summary>Worked solution</summary>

Solve $(1-\alpha)^k=1/2$ to get $k=\log(.5)/\log(1-\alpha)$ for a gain strictly between zero and one. Round up for the first integer count with at most half the weight. Count pulls of that arm, which may be widely separated in real time.

</details>

**Related topics.** [Exploration vs Exploitation (epsilon-greedy, UCB, Thompson Sampling)](../notes/04_exploration_exploitation.md) · [Contextual Bandits](../notes/09_contextual_bandits.md)

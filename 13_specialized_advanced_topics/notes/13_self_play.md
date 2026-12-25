# 13.1m · Self-Play in Zero-Sum Games

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/13_self_play.md) · [Lecture](../lectures/13_self_play.md) · [Notebook](../notebooks/13_self_play.ipynb)

### 1. The Big Picture (What & Why)

**How can two learners improve when neither has expert demonstrations?**

Self-play generates experience against versions of the learning policy or other evolving opponents. A learner facing only one fixed opponent can exploit its quirks. Training against a history of strategies can reward responses that remain useful as the opponent changes.

**Real-world analogy.** Two practice partners alternate tactics. Each keeps a record of past moves so a trick that worked once cannot replace a balanced strategy.

**Best used for.** Competitive settings with a simulator and a clear payoff. A two-player zero-sum matrix game makes the feedback loop explicit.

### 2. How It Works (Intuition & Algorithm)

~~~text
Initialize empirical action frequencies for each role
      |
      v
Compute both best responses to the previous opponent mixtures
      |
      v
Update both averages and test against best responses
~~~

### 3. Visual / Diagram

![Self-Play in Zero-Sum Games · The last pair of actions can keep changing even as the empirical strategies become harder to exploit.](../diagrams/13_self_play.svg)

The last pair of actions can keep changing even as the empirical strategies become harder to exploit.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $A$ | r by c payoff matrix for the row player |
| $p,q$ | probability vectors over row and column actions |
| $e_i$ | unit vector for action i |
| $t$ | number of past observations including initialization |
| $g$ | best-response gap |

$$
u(p,q)=p^\top A q,\quad i^*=\arg\max_i(Aq)_i,\qquad j^*=\arg\min_j(A^\top p)_j\tag{1}
$$

The column player receives the negative of u. Against a fixed mixture each player's objective is linear, so at least one pure action is optimal. Simultaneous fictitious play chooses both responses from the old frequencies and averages in one new observation.

$$
p^+=\frac{tp+e_{i^*}}{t+1},\qquad q^+=\frac{tq+e_{j^*}}{t+1},\qquad g=\max_i(Aq)_i-\min_j(A^\top p)_j\tag{2}
$$

The gap sums the two players' possible unilateral gains. It is nonnegative and zero exactly at a saddle point. This full-information model uses known payoffs. Large self-play systems may instead estimate values from sampled games and train a policy.

#### Worked example

Multiply **Matching pennies payoff** by **Column mixture**. Predict the shape of **Row action values** and work out its first entry.

![Matching pennies payoff times Column mixture gives Row action values](../diagrams/matrix/13_self_play.svg)

$$
\begin{bmatrix}1&-1\\-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0.75\\0.25\end{bmatrix}=\begin{bmatrix}0.5\\-0.5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0.75) + (-1)(0.25)=0.5$. Matching the first action yields 0.5 and the other action yields minus 0.5 in expectation. A uniform column mixture makes the row player indifferent.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| History window | opponent diversity | can cycle against recent tactics | slow response to changes |
| Exploration rate | random actions in sampled play | poor coverage | weak exploitation of learned tactics |

**Strengths**

- Produces its own training opponents.
- Best responses expose hidden weaknesses.

**Limitations**

- A recent win rate can hide cycles.
- Game assumptions matter for convergence.

**Time and space.** Dense matrix responses take $O(rc)$ work and $O(rc+r+c)$ storage per round including the payoff matrix. Drawing one action by a cumulative scan takes $O(r)$ or $O(c)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate simultaneous fictitious play in matching pennies and compare the gaps of last actions and historical mixtures.

**Sanity check.** Check both mixtures sum to one. A uniform pair has zero gap, while any pure pair has gap two.

[Open the problem set](../notebooks/13_self_play.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is a fifty percent win rate against a copy proof of equilibrium?**

<details>
<summary>Worked solution</summary>

No. In a symmetric zero-sum game even an exploitable policy can break even against itself. Test against best responses or a varied opponent pool.

</details>

**Related topics.** [Online Learning](../notes/09_online_learning.md) · [Continual Learning](../notes/10_continual_learning.md) · [Curriculum Learning](../notes/11_curriculum_learning.md)

Further reading · [Game theory lecture notes · Fictitious play](https://eml.berkeley.edu/~fechenique/lecture_notes/game_theory.pdf)

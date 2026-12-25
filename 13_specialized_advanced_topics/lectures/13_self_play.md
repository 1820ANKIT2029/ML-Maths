# 13.1m · Self-Play in Zero-Sum Games

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/13_self_play.md) · [Lecture](../lectures/13_self_play.md) · [Notebook](../notebooks/13_self_play.ipynb)

## 1. How can two learners improve when neither has expert demonstrations?

Self-play generates experience against versions of the learning policy or other evolving opponents. A learner facing only one fixed opponent can exploit its quirks. Training against a history of strategies can reward responses that remain useful as the opponent changes.

![Self-Play in Zero-Sum Games · The last pair of actions can keep changing even as the empirical strategies become harder to exploit.](../diagrams/13_self_play.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Matching pennies payoff** by **Column mixture**. Predict the shape of **Row action values** and work out its first entry.

![Matching pennies payoff times Column mixture gives Row action values](../diagrams/matrix/13_self_play.svg)

$$
\begin{bmatrix}1&-1\\-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0.75\\0.25\end{bmatrix}=\begin{bmatrix}0.5\\-0.5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0.75) + (-1)(0.25)=0.5$. Matching the first action yields 0.5 and the other action yields minus 0.5 in expectation. A uniform column mixture makes the row player indifferent.

## 4. Why is the gap always nonnegative?

The expected payoff is an average of row action values under p and also of column action values under q. Any weighted average lies between its extremes.

$$
\min_j(A^\top p)_j\le p^\top Aq\le\max_i(Aq)_i\tag{4}
$$

Subtract the lower bound from the upper. Equality throughout means neither side benefits from deviating alone.

**Is a fifty percent win rate against a copy proof of equilibrium?**

No. In a symmetric zero-sum game even an exploitable policy can break even against itself. Test against best responses or a varied opponent pool.

## 5. Design choices and computational cost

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

## 6. Experiment

Simulate simultaneous fictitious play in matching pennies and compare the gaps of last actions and historical mixtures.

Check both mixtures sum to one. A uniform pair has zero gap, while any pure pair has gap two.

## 7. Problems for review

**1. Why update both players from the same old state?**

<details>
<summary>Worked solution</summary>

If the second player observes the first player's new move, the procedure becomes sequential and changes the information available at decision time.

</details>

**2. Change how ties are broken. Which parts of the trajectory should persist?**

<details>
<summary>Worked solution</summary>

The early action sequences may differ. The equilibrium of matching pennies remains the uniform pair, and each pure action pair is still exploitable.

</details>

[Open the problem set](../notebooks/13_self_play.ipynb) · [Online Learning](../notes/09_online_learning.md) · [Continual Learning](../notes/10_continual_learning.md) · [Curriculum Learning](../notes/11_curriculum_learning.md)

Further reading · [Game theory lecture notes · Fictitious play](https://eml.berkeley.edu/~fechenique/lecture_notes/game_theory.pdf)

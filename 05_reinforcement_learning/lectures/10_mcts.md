# 05.1j · Monte Carlo Tree Search (MCTS)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/10_mcts.md) · [Full lecture](../lectures/10_mcts.md) · [Problem set](../notebooks/10_mcts.ipynb)

## 1. Which branch deserves the next simulation?

A planner has time to simulate only a fraction of future moves. One branch looks good after two visits while another has hundreds of reliable results.

Monte Carlo tree search allocates simulated trajectories to promising and uncertain branches. Exhaustive lookahead grows exponentially with depth. Selective search can reuse past trials.

![select path → expand leaf → estimate return → back up visits](../diagrams/10_mcts.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $N,N_a$ | parent and edge visit counts |
| $W_a,Q_a$ | edge return sum and mean |
| $c$ | exploration constant |
| $B$ | edge by simulation incidence |
| $g$ | simulation returns |

$$
U_a=Q_a+c\sqrt{\log N/N_a},\qquad Q=\operatorname{diag}(B\mathbf1)^{-1}Bg\tag{1}
$$

$$
a_{\rm root}=\arg\max_a N_a\tag{2}
$$

Visit untried edges first. For simulations with a shared return convention, the incidence matrix collects contributions to each edge. If an edge already has $n$ visits and receives return $G$, its new mean is

$$
Q'=\frac{nQ+G}{n+1}=Q+\frac{G-Q}{n+1}.\tag{3}
$$

For intermediate rewards use the return from each edge's own time onward. In alternating zero-sum games switch perspective consistently. The optimistic score allocates search. The final visit decision serves a different purpose.

## 3. A worked example

Find entry $(1,1)$ of **Return sums** by pairing the first row of **Visited edges** with the first column of **Returns**. Predict the output shape first.

![Visited edges times Returns gives Return sums.](../diagrams/matrix/10_mcts.svg)

$$
\begin{bmatrix}1&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\1/2\end{bmatrix}=\begin{bmatrix}3/2\\0\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1) + (0)(0) + (1)(1/2)=3/2$. Edge counts are 2 and 1. Divide sums 1.5 and 0 by the respective counts to obtain .75 and 0.

## 4. Why can a lower-valued edge still receive a visit?

For two edges with means .7 and .5 and counts 100 and 1, the bonus difference at $c=.2$ is $.2\sqrt{\log101}(1-.1)$, about .387. It exceeds the .2 mean gap.

### Can the first few simulations prefer the wrong branch?

In the lab the two leaves on the left have means .9 and .1, while the right leaves both pay .6 in expectation. Uniform continuation gives the left branch only .5. Let $p$ be the probability of selecting its better leaf.

$$
V_L=.9p+.1(1-p)=.1+.8p,\qquad V_L>.6\iff p>.625.\tag{5}
$$

The root choice changes as the child policy improves. A tree edge's historical average mixes samples from different continuation policies. This is one reason a short search can misrank the best branch.

## 5. From the equations to a decision

1. Traverse existing nodes by an optimistic score.
2. Expand a new child and evaluate its continuation.
3. Back up returns to visited edges and choose a well-visited root action.

**Conditions.** Use a simulator with the same transition and reward conventions as the task.

**Failure mode.** A leaf score for the opponent requires a sign change before a parent backup.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Search budget | visits | missed branches | decision latency |
| Exploration constant | bonus | early lock-in | diffuse search |

**Strengths**

- Anytime planning
- Concentrates computation

**Weaknesses**

- Simulator bias
- Memory growth

**Time and space.** For $B_s$ simulations of depth $H$ and branching $m$, selection costs $O(B_s Hm)$ plus rollout cost. One expansion per simulation stores $O(B_s m)$ edge statistics. Root choice costs $O(m)$.

## 6. Experiment

Build a two-level UCT search with four Bernoulli leaves. Track the fraction of root visits allocated to the branch with the best leaf.

<details>
<summary>Interpret the comparison</summary>

The left branch contains the best leaf and a poor alternative. Search must learn at both levels. Compare several seeds.

</details>

## 7. Problem set

1. Why can a lower-valued edge still receive a visit?
2. Find entry $(1,1)$ of **Return sums** by pairing the first row of **Visited edges** with the first column of **Returns**. Predict the output shape first.
3. Build a two-level UCT search with four Bernoulli leaves. Track the fraction of root visits allocated to the branch with the best leaf.
4. Can the first few simulations prefer the wrong branch? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/10_mcts.ipynb) · [AlphaZero / MuZero](../notes/32_alphazero_muzero.md) · [Exploration vs Exploitation (epsilon-greedy, UCB, Thompson Sampling)](../notes/04_exploration_exploitation.md)

Further reading · [Sutton and Barto, Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)

# 05.5g · Goal-Conditioned RL

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/41_goal_conditioned_rl.md) · [Full lecture](../lectures/41_goal_conditioned_rl.md) · [Problem set](../notebooks/41_goal_conditioned_rl.ipynb)

## 1. Can a failed attempt teach us how to reach a different goal?

A robot was asked to reach cell four but stopped at cell two. The same experience demonstrates a successful route to cell two.

Goal-conditioned RL gives the policy a desired outcome as an input. Hindsight replay reuses trajectories with alternative goals they achieved. Sparse success signals leave many failed attempts without any positive reward for the original task.

![store episode → choose achieved goal → recompute rewards → update goal values](../diagrams/41_goal_conditioned_rl.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $g$ | desired goal |
| $h(s)$ | achieved goal |
| $Q_g$ | action values conditioned on g |
| $D$ | goal completion indicator |
| $P_a$ | physical transition matrix |

$$
r_g(s')=\mathbf1[h(s')=g],\qquad y=r_g(s')+\gamma(1-D)\max_bQ_g(s',b)\tag{1}
$$

$$
Q_g(:,a)=P_a[r_g+\gamma(\mathbf1-D_g)\odot V_g]\tag{2}
$$

For first-hit tasks $D_g$ marks success, $V_g$ is the column of row maxima and $r_g$ is indexed by successor. The matrix equation applies to nonterminal source states when termination is determined by the successor and goal. For other terminal conditions use the appropriate joint law of successor and termination. In a first-hit episode drop transitions after the relabeled goal has already been reached. Changing the goal reuses the physical transition only when $P_a$ is goal independent.

The displayed matrix target averages over actual transitions. Hindsight conditioning can change the sampled successor distribution under stochastic dynamics. The deterministic example avoids this selection effect.

## 3. A worked example

Find entry $(1,1)$ of **Immediate rewards** by pairing the first row of **Transition rows** with the first column of **Goal rewards**. Predict the output shape first.

![Transition rows times Goal rewards gives Immediate rewards.](../diagrams/matrix/41_goal_conditioned_rl.svg)

$$
\begin{bmatrix}0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&0\\1&0\\0&1\end{bmatrix}=\begin{bmatrix}1&0\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (1)(1) + (0)(0)=1$. From cells zero and one the move goes to cells one and two. The two reward columns ask for one and two respectively. Changing the goal switches which transition counts as success.

## 4. Why recompute the terminal flag too?

If the new goal is reached and the original nonterminal flag survives, the target adds future value after the relabeled task has already ended. With reward 1, discount .9 and continuation value 2 this would give 2.8 instead of 1.

### How many useful relabels can a trajectory supply?

Consider $H$ transitions without early termination and distinct achieved goals at times $0$ through $H$. The transition starting at $t$ can be paired with goals at times $t+1,\ldots,H$, giving $H-t$ choices. Reversing the resulting sum gives $1+\cdots+H$. Pairing it with its reverse gives $H$ copies of $H+1$, so

$$
\sum_{t=0}^{H-1}(H-t)=\frac{H(H+1)}2.\tag{4}
$$

All these relabels share the same underlying physical transitions. Counting them as independent episodes would overstate the evidence. Split trajectories before relabeling and evaluate on new episodes with goals drawn from the intended distribution.

## 5. From the equations to a decision

1. Append the desired goal to policy inputs.
2. Select a future achieved goal from the same episode for replay.
3. Recompute reward and termination before an off-policy update.

**Conditions.** Use deterministic goal-independent dynamics for this exercise. Match success to the intended task definition.

**Failure mode.** Relabeled training success is not evaluation on the requested goal distribution.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Relabel ratio | reuse | little reward | neglect original goals |
| Success tolerance | goal region | rare hits | trivial success |

**Strengths**

- Reuses failures
- Shares knowledge across goals

**Weaknesses**

- Requires goal labels
- Selection bias in stochastic tasks

**Time and space.** A table for $n$ states, $m$ actions and $G$ goals stores $O(nmG)$ numbers. Each of $k$ relabels scans $m$ actions, and a decision costs $O(m)$.

## 6. Experiment

Replay the same failed two-step attempt with and without achieved goals. Inspect the start value for goals two and four separately.

<details>
<summary>Interpret the comparison</summary>

The table can learn the route to two. It cannot infer the unseen final steps to four from this log alone.

</details>

## 7. Problem set

1. Why recompute the terminal flag too?
2. Find entry $(1,1)$ of **Immediate rewards** by pairing the first row of **Transition rows** with the first column of **Goal rewards**. Predict the output shape first.
3. Replay the same failed two-step attempt with and without achieved goals. Inspect the start value for goals two and four separately.
4. How many useful relabels can a trajectory supply? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/41_goal_conditioned_rl.ipynb) · [Reward Shaping & Potential-Based Shaping](../notes/05_reward_shaping.md) · [Offline RL (Batch RL)](../notes/40_offline_rl.md)

Further reading · [Research paper](https://arxiv.org/abs/1707.01495)

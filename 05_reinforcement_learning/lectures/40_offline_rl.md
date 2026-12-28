# 05.5f · Offline RL (Batch RL)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/40_offline_rl.md) · [Full lecture](../lectures/40_offline_rl.md) · [Problem set](../notebooks/40_offline_rl.ipynb)

## 1. How can an action with no data win a greedy comparison?

An archive records choices from a conservative policy. A fitted value function assigns a high score to an action no one tried. No new experience is available to correct it.

Offline RL learns a decision policy entirely from a fixed dataset of past interactions. Online exploration can correct optimistic errors. Offline updates must handle missing action coverage directly.

![fixed log → Bellman fit → penalize unsupported scores → evaluate overlap](../diagrams/40_offline_rl.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $Q$ | B by m table of predicted scores |
| $M$ | one-hot logged actions |
| $y$ | frozen Bellman targets |
| $\alpha$ | conservative weight |
| $\mathbf1$ | ones column |
| $\gamma$ | discount below one |

$$
q=(M\odot Q)\mathbf1,\qquad y_i=r_i+\gamma(1-d_i)\max_a Q^-(s'_i,a)\tag{1}
$$

$$
L=\frac{\|q-y\|^2}{2B}+\frac{\alpha}{B}\sum_i\left[\log\sum_a e^{Q_{ia}}-q_i\right]\tag{2}
$$

Here $B$ is batch size, $m$ is action count, $r_i$ is logged reward, $d_i$ marks termination and $Q^-$ is a frozen critic. The second term is a discrete conservative Q-learning variant. The derivative of $\log\sum_a e^{Q_{ia}}$ with respect to $Q_{ij}$ is $e^{Q_{ij}}/\sum_a e^{Q_{ia}}$, while $\partial q_i/\partial Q_{ij}=M_{ij}$. Thus

$$
\nabla_Q L_{\rm penalty}=\frac{\alpha}{B}(\operatorname{softmax}_{\rm row}Q-M).\tag{3}
$$

For $\alpha>0$, an unchosen action gets a positive penalty derivative, so descent lowers its score when the row is optimized directly. For a single state with one shared score vector, sum these row derivatives to obtain $\alpha(\operatorname{softmax}(Q_{1:})-\frac1B\sum_i M_{i:})$. This regularizer changes the preference for unsupported actions. It cannot recover their actual rewards.

## 3. A worked example

Find entry $(1,1)$ of **Observed scores** by pairing the first row of **Logged action mask** with the first column of **Scores**. Predict the output shape first.

![Logged action mask times Scores gives Observed scores.](../diagrams/matrix/40_offline_rl.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\8\end{bmatrix}=\begin{bmatrix}1\\2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1) + (0)(2) + (0)(8)=1$. The data constrain values 1 and 2. A third score of 8 can win greedily while making no contribution to the logged prediction error.

## 4. Can a held-out split identify the reward of a never-observed action?

Construct two environments that agree on every logged action but give the missing action rewards −10 and 10. Their logged distributions are identical while their best actions differ. No split of the same log can distinguish them.

### Why does a one-step importance estimate need overlap?

Suppose actions come from behavior distribution $b$ and the target distribution is $\pi$. For one fixed state with mean reward $r_a$, cancel the behavior probabilities only on actions with positive support.

$$
E_b\left[\frac{\pi(A)}{b(A)}R\right]=\sum_{a:b(a)>0}\pi(a)r_a.\tag{5}
$$

This equals the target expectation under coverage. If an action has positive target probability and zero behavior probability its contribution is absent. Under coverage the second moment is $\sum_{a:b(a)>0}\pi(a)^2E[R^2\mid a]/b(a)$. Very small behavior probabilities can therefore create high variance even with full coverage.

## 5. From the equations to a decision

1. Split data by episode before learning.
2. Fit action values with a fixed-data loss and a conservative term.
3. Inspect action coverage and evaluate using held-out evidence.

**Conditions.** Estimate policy quality only under defensible coverage assumptions. Separate behavior data from any independent simulator.

**Failure mode.** Small offline TD error does not prove high deployed return.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Conservative weight | penalty | optimism | overly restrictive policy |
| Discount | backup reach | short horizon | error amplification |

**Strengths**

- No new collection
- Explicit coverage analysis

**Weaknesses**

- Unidentifiable actions
- Difficult evaluation

**Time and space.** For $B$ samples and $m$ actions the penalty costs $O(Bm)$ time and score storage beyond network passes. Greedy inference scans $m$ outputs.

## 6. Experiment

Compare ordinary and conservative fitting on a one-state terminal log. Initialize the unseen action optimistically and track its score.

<details>
<summary>Interpret the comparison</summary>

The outcome for action three is deliberately hidden. Report the policy choice and the absence of evidence separately.

</details>

## 7. Problem set

1. Can a held-out split identify the reward of a never-observed action?
2. Find entry $(1,1)$ of **Observed scores** by pairing the first row of **Logged action mask** with the first column of **Scores**. Predict the output shape first.
3. Compare ordinary and conservative fitting on a one-state terminal log. Initialize the unseen action optimistically and track its score.
4. Why does a one-step importance estimate need overlap? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/40_offline_rl.ipynb) · [Q-Learning](../notes/11_q_learning.md) · [Imitation Learning](../notes/36_imitation_learning.md)

Further reading · [Research paper](https://arxiv.org/abs/2006.04779)

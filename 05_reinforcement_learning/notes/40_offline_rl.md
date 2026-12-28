# 05.5f · Offline RL (Batch RL)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/40_offline_rl.md) · [Full lecture](../lectures/40_offline_rl.md) · [Problem set](../notebooks/40_offline_rl.ipynb)

### 1. The Big Picture (What & Why)

**How can an action with no data win a greedy comparison?**

An archive records choices from a conservative policy. A fitted value function assigns a high score to an action no one tried. No new experience is available to correct it.

- **What is it?** Offline RL learns a decision policy entirely from a fixed dataset of past interactions.
- **Why use it?** Online exploration can correct optimistic errors. Offline updates must handle missing action coverage directly.
- **Real-world analogy.** Plan using an archive of past trips with no opportunity to test a new shortcut.
- **Best used for.** Logged trajectories with known limitations and meaningful overlap.

### 2. How It Works (Intuition & Algorithm)

1. Split data by episode before learning.
2. Fit action values with a fixed-data loss and a conservative term.
3. Inspect action coverage and evaluate using held-out evidence.

### 3. Visual / Diagram

~~~text
fixed log
   |
   +--> Bellman fit
   |
   +--> penalize unsupported scores
   |
   +--> evaluate overlap
~~~

![fixed log → Bellman fit → penalize unsupported scores → evaluate overlap](../diagrams/40_offline_rl.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Observed scores** by pairing the first row of **Logged action mask** with the first column of **Scores**. Predict the output shape first.

![Logged action mask times Scores gives Observed scores.](../diagrams/matrix/40_offline_rl.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\8\end{bmatrix}=\begin{bmatrix}1\\2\end{bmatrix}\tag{4}
$$

The first entry is $(1)(1) + (0)(2) + (0)(8)=1$. The data constrain values 1 and 2. A third score of 8 can win greedily while making no contribution to the logged prediction error.

**Key assumptions.** Estimate policy quality only under defensible coverage assumptions. Separate behavior data from any independent simulator.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare ordinary and conservative fitting on a one-state terminal log. Initialize the unseen action optimistically and track its score.

**Sanity check.** The outcome for action three is deliberately hidden. Report the policy choice and the absence of evidence separately.

[Open the problem set](../notebooks/40_offline_rl.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Small offline TD error does not prove high deployed return.

**Self-test.** Can a held-out split identify the reward of a never-observed action?

<details>
<summary>Worked solution</summary>

Construct two environments that agree on every logged action but give the missing action rewards −10 and 10. Their logged distributions are identical while their best actions differ. No split of the same log can distinguish them.

</details>

**Related topics.** [Q-Learning](../notes/11_q_learning.md) · [Imitation Learning](../notes/36_imitation_learning.md)

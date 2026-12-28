# 05.5b · Imitation Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/36_imitation_learning.md) · [Full lecture](../lectures/36_imitation_learning.md) · [Problem set](../notebooks/36_imitation_learning.ipynb)

### 1. The Big Picture (What & Why)

**Why can a policy with low test error leave the road?**

All demonstrations show the vehicle near the center line. A small steering error puts it near the shoulder, where the training data contain no recovery actions.

- **What is it?** Imitation learning fits decisions from expert examples. Dataset aggregation asks for expert labels in states the learner actually visits.
- **Why use it?** Ordinary behavioral cloning evaluates predictions on expert states and may miss its own drift.
- **Real-world analogy.** Practice recovering from mistakes as well as copying perfect performances.
- **Best used for.** Tasks with reliable demonstrations or an expert able to label learner states.

### 2. How It Works (Intuition & Algorithm)

1. Split demonstrations by trajectory.
2. Fit a supervised policy then visit states under the learner.
3. For DAgger query expert actions there, aggregate examples and refit.

### 3. Visual / Diagram

~~~text
expert pairs
   |
   +--> fit clone
   |
   +--> roll out learner
   |
   +--> label new states
~~~

![expert pairs → fit clone → roll out learner → label new states](../diagrams/36_imitation_learning.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | state features by row |
| $Y$ | expert action rows |
| $W$ | policy coefficient matrix |
| $D_k$ | aggregated data |
| $d_\pi$ | state distribution under policy |

$$
\hat Y=XW,\qquad W^*=\arg\min_W\|XW-Y\|_F^2\tag{1}
$$

$$
D_{k+1}=D_k\cup\{(s,\pi_E(s)):s\sim d_{\pi_k}\}\tag{2}
$$

Each output column contributes a separate squared residual. The gradient matrix is $2X^\top(XW-Y)$, giving the normal equations $X^\top XW=X^\top Y$. They constrain only directions present in the demonstrations. Here $\pi_E$ is the expert and $\pi_k$ the current learner. Adding recovery states changes the design and where the loss is measured.

Couple learner and expert to the same start and disturbances until the first mistake $T$. If the conditional mistake probability at each error-free step is at most $\epsilon$, then $P(T=t)\le\epsilon$ and $P(T\le t)\le t\epsilon$. Assume at most one unit of extra cost on the mistake step and each later step. Since earlier costs agree, the **expected** cumulative excess over $H$ steps is at most $\sum_{t=1}^H P(T\le t)\le\epsilon H(H+1)/2$. This need not hold for each individual rollout.

#### Worked example

Find entry $(1,1)$ of **Expert actions** by pairing the first row of **States and bias** with the first column of **Feedback weights**. Predict the output shape first.

![States and bias times Feedback weights gives Expert actions.](../diagrams/matrix/36_imitation_learning.svg)

$$
\begin{bmatrix}0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1/2\\0\end{bmatrix}=\begin{bmatrix}0\\-1/2\end{bmatrix}\tag{3}
$$

The first entry is $(0)(-1/2) + (1)(0)=0$. At zero offset the expert does nothing. At offset one it steers back by .5. Observing only the first row gives no information about the slope.

**Key assumptions.** A DAgger-style experiment needs an expert available at learner states.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Aggregation rounds | coverage | few recoveries | label expense |
| Expert mixture | teacher control | early drift | few learner states |

**Strengths**

- No reward design
- Uses demonstrations

**Weaknesses**

- Expert dependence
- State distribution shift

**Time and space.** For $n$ rows and $d$ features with $n\ge d$, dense scalar regression costs $O(nd^2)$ time and $O(nd)$ storage. Acting takes $O(d)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit a minimum-norm clone at zero offset. Collect a learner rollout and ask a simulated expert to label it. Compare both policies on a fresh disturbed trajectory.

**Sanity check.** Use identical disturbances for both evaluations. Keep the test rollout out of the aggregated design.

[Open the problem set](../notebooks/36_imitation_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Randomly splitting consecutive frames leaks near-identical states across folds.

**Self-test.** Why does repeating perfect center-line demonstrations fail to identify steering strength?

<details>
<summary>Worked solution</summary>

Every feature row then equals $(0,1)$. The Gram matrix has a zero first row and column. Every slope with zero intercept achieves zero training loss. A nonzero recovery example identifies the missing direction.

</details>

**Related topics.** [Inverse Reinforcement Learning (IRL)](../notes/35_inverse_rl.md) · [Offline RL (Batch RL)](../notes/40_offline_rl.md)

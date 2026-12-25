# 10.5c · POMO · Policy Optimization with Multiple Optima

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/26_pomo.md) · [Lecture](../lectures/26_pomo.md) · [Notebook](../notebooks/26_pomo.ipynb)

### 1. The Big Picture (What & Why)

**How can several equivalent starting points improve route learning?**

A closed tour through four cities can be described from any of its four starting cities. POMO deliberately tries different first choices on the same instance, then compares the sampled completions against their shared mean reward.

### 2. How It Works (Intuition & Algorithm)

~~~text
Encode an instance once
      |
      v
Force distinct valid starts and sample continuations
      |
      v
Center rewards within the instance and update one shared policy
~~~

### 3. Visual / Diagram

![POMO · Policy Optimization with Multiple Optima · A–B–C–D–A and B–C–D–A–B use the same directed edges. Other sampled completions can cost more.](../diagrams/26_pomo.svg)

A–B–C–D–A and B–C–D–A–B use the same directed edges. Other sampled completions can cost more.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $K$ | number of forced starts |
| $R$ | K route rewards such as negative cost |
| $J$ | centering matrix |
| $g_k$ | gradient of log probability for continuation k |
| $\theta$ | shared policy weights |
| $\eta$ | positive step size |

$$
J=I-\frac1K\mathbf1\mathbf1^\top,\qquad a=JR=R-\bar R\mathbf1,\qquad \bar R=\frac1K\sum_kR_k\tag{1}
$$

Subtracting the shared mean removes an instance-wide offset. Positive advantages a correspond to shorter routes when rewards equal negative costs. Only the sampled continuation contributes a log probability because the first move is prescribed.

$$
g_k=\sum_{t\ge2}\nabla_\theta\log p_\theta(\pi_{kt}\mid\pi_{k,<t},G),\quad \theta\leftarrow\theta+\frac\eta K\sum_k a_k g_k\tag{2}
$$

Here G is the instance and $\pi_{kt}$ is a selected action. Stop gradients through the advantages. Including each sample in its own baseline rescales the expected gradient under conditional independence. During evaluation choose the lowest-cost feasible completion across starts.

#### Worked example

Multiply **Centering matrix** by **Rewards**. Predict the shape of **Advantages** and compute its top-left entry.

![Centering matrix times Rewards gives Advantages](../diagrams/matrix/26_pomo.svg)

$$
\begin{bmatrix}2/3&-1/3&-1/3\\-1/3&2/3&-1/3\\-1/3&-1/3&2/3\end{bmatrix}\quad\times\quad\begin{bmatrix}-8\\-11\\-8\end{bmatrix}=\begin{bmatrix}1\\-2\\1\end{bmatrix}\tag{3}
$$

The first entry is $(2/3)(-8) + (-1/3)(-11) + (-1/3)(-8)=1$. The average reward is minus nine. The two shorter routes receive plus one each while the longer route receives minus two. The advantages sum to zero.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Start count | diversity of completions | weak within-instance comparison | heavy decoder workload |

**Strength.** Reuses an encoder and exploits equivalent solutions.

**Assumptions and limitations.** Some tasks lack equivalent starts. Identical rewards provide no relative gradient signal.

**Time and space.** For K starts and T steps with n candidate scores of width d, decoding costs $O(KTnd)$ work and $O(Kn)$ current scores.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute costs for rotated tours and for a longer crossing route on a square. Compare full-mean and leave-one-out advantages.

**Sanity check.** Rotations should have equal cost. The two centering conventions must agree after the predicted scaling.

[Open the problem set](../notebooks/26_pomo.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why is one start insufficient for this baseline?**

<details>
<summary>Worked solution</summary>

The mean equals its only observation. Every advantage is then zero.

</details>

**Related topics.** [Pointer Networks](../notes/24_pointer_networks.md) · [Attention Model for Vehicle Routing](../notes/25_attention_vrp.md)

Further reading · [POMO](https://arxiv.org/abs/2010.16011) · [AM](https://arxiv.org/abs/1803.08475)

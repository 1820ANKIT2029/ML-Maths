# 10.5c · POMO · Policy Optimization with Multiple Optima

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/26_pomo.md) · [Lecture](../lectures/26_pomo.md) · [Notebook](../notebooks/26_pomo.ipynb)

**Syllabus coverage.** POMO

## 1. How can several equivalent starting points improve route learning?

A closed tour through four cities can be described from any of its four starting cities. POMO deliberately tries different first choices on the same instance, then compares the sampled completions against their shared mean reward.

![POMO · Policy Optimization with Multiple Optima · A–B–C–D–A and B–C–D–A–B use the same directed edges. Other sampled completions can cost more.](../diagrams/26_pomo.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Centering matrix** by **Rewards**. Predict the shape of **Advantages** and compute its top-left entry.

![Centering matrix times Rewards gives Advantages](../diagrams/matrix/26_pomo.svg)

$$
\begin{bmatrix}2/3&-1/3&-1/3\\-1/3&2/3&-1/3\\-1/3&-1/3&2/3\end{bmatrix}\quad\times\quad\begin{bmatrix}-8\\-11\\-8\end{bmatrix}=\begin{bmatrix}1\\-2\\1\end{bmatrix}\tag{3}
$$

The first entry is $(2/3)(-8) + (-1/3)(-11) + (-1/3)(-8)=1$. The average reward is minus nine. The two shorter routes receive plus one each while the longer route receives minus two. The advantages sum to zero.

### What is the relation to a leave-one-out baseline?

Define $\bar R_{-k}$ as the mean over the other starts. Split the full average into one own contribution and K minus one others.

$$
R_k-\bar R=\frac{K-1}{K}(R_k-\bar R_{-k})\tag{4}
$$

For three starts the full-mean signal is two thirds of the leave-one-out signal. Its sign is unchanged. The exact identity holds whenever $K>1$.

To justify the expected update, condition on the instance and fixed starts. For each normalized continuation law with parameter-independent support, $E[g_k]=\nabla_\theta\sum_\pi p_{\theta,k}(\pi)=0$. If continuations are independent under this conditioning, $E[\bar R_{-k}g_k]=E[\bar R_{-k}]E[g_k]=0$. For rewards with no direct parameter dependence, $E[R_kg_k]=\nabla_\theta E[R_k]$. Therefore

$$
E\left[\frac1K\sum_k a_kg_k\right]=\frac{K-1}{K}\nabla_\theta\left(\frac1K\sum_k E[R_k]\right).
$$

Coupled draws can invalidate the zero cross terms even though the sample identity still holds.

## 4. Why is one start insufficient for this baseline?

The mean equals its only observation. Every advantage is then zero.

### How does adding a fixed cost to every tour affect the advantages?

It changes all rewards by the same constant and $J\mathbf1=0$. The centered quantities are identical.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Start count | diversity of completions | weak within-instance comparison | heavy decoder workload |

**Strength.** Reuses an encoder and exploits equivalent solutions.

**Assumptions and limitations.** Some tasks lack equivalent starts. Identical rewards provide no relative gradient signal.

**Time and space.** For K starts and T steps with n candidate scores of width d, decoding costs $O(KTnd)$ work and $O(Kn)$ current scores.

## 6. Experiment

Compute costs for rotated tours and for a longer crossing route on a square. Compare full-mean and leave-one-out advantages.

<details>
<summary>Worked solution</summary>

Rotations should have equal cost. The two centering conventions must agree after the predicted scaling.

</details>

## 7. Problem set

1. Why is one start insufficient for this baseline?
2. How does adding a fixed cost to every tour affect the advantages?
3. Compute costs for rotated tours and for a longer crossing route on a square. Compare full-mean and leave-one-out advantages.

[Open the problem set](../notebooks/26_pomo.ipynb) · [Pointer Networks](../notes/24_pointer_networks.md) · [Attention Model for Vehicle Routing](../notes/25_attention_vrp.md)

Further reading · [POMO](https://arxiv.org/abs/2010.16011) · [AM](https://arxiv.org/abs/1803.08475)

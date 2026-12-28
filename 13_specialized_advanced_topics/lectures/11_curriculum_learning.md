# 13.1k · Curriculum Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/11_curriculum_learning.md) · [Lecture](../lectures/11_curriculum_learning.md) · [Notebook](../notebooks/11_curriculum_learning.ipynb)

## 1. Can changing the order of the same training examples change what a model learns?

Curriculum learning controls when examples enter training or how strongly they are weighted. Early emphasis on simple patterns can stabilize initial updates. A schedule must eventually expose the learner to the cases that matter at deployment.

![Curriculum Learning · Schedule length changes the number of updates spent on hard cases even with the same total budget.](../diagrams/11_curriculum_learning.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $d_i$ | fixed difficulty score of training example i |
| $c_t$ | difficulty cutoff at step t |
| $a_t$ | n-vector of nonnegative example weights |
| $D_t$ | diagonal weight matrix |
| $X,y$ | n by p training design and n responses |
| $w$ | p model coefficients |

$$
a_{ti}=\mathbf1[d_i\le c_t],\quad D_t=\operatorname{diag}(a_t),\quad J_t(w)=\frac{(Xw-y)^\top D_t(Xw-y)}{2\mathbf1^\top a_t}\tag{1}
$$

Divide by the sum of weights to preserve the scale of the average as the active pool grows. Require at least one eligible example. The gradient is a weighted sum of per-example gradients.

$$
w_{t+1}=w_t-\eta_t\frac{X^\top D_t(Xw_t-y)}{\mathbf1^\top a_t}\tag{2}
$$

The positive rate is $\eta_t$. Uniform sampling over eligible cases gives row $i$ probability $a_{ti}/\sum_j a_{tj}$. The expected single-row gradient is therefore exactly the weighted gradient above. Once all cases enter, the objective becomes ordinary empirical loss. For a unique convex optimum and sufficient final training, early differences may vanish.

## 3. A worked example

Multiply **Stage averaging** by **Group losses**. Predict the shape of **Stage objectives** and work out its first entry.

![Stage averaging times Group losses gives Stage objectives](../diagrams/matrix/11_curriculum_learning.svg)

$$
\begin{bmatrix}1&0&0\\0.5&0.5&0\\0.25&0.25&0.5\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\5\end{bmatrix}=\begin{bmatrix}1\\1.5\\3.25\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(2) + (0)(5)=1$. These normalized group weights assume twice as many hard cases as either other group. At fixed parameters the objective rises from one to 3.25 as harder groups enter. That increase alone does not indicate deterioration.

## 4. Why can the order matter even for a convex quadratic?

For scalar loss centered at target a, a gradient update is $T_a(w)=(1-\eta)w+\eta a$. Apply the updates for a and b in opposite orders and subtract.

$$
T_b(T_a(w))-T_a(T_b(w))=\eta^2(b-a)\tag{4}
$$

For $0<\eta<1$ in this scalar example, the older target has weight $\eta(1-\eta)$ and the newer one has weight $\eta$. Larger rates can give signed weights. This effect alone does not establish the best schedule.

**Can a smaller early training loss prove a curriculum is better?**

No. Different examples enter that average. Use a common validation distribution and a controlled baseline.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Starting fraction | initial variety | narrow early exposure | little curriculum effect |
| Ramp length | time to full coverage | abrupt transition | hard cases undertrained |

**Strengths**

- Can reduce early gradient noise.
- Makes exposure to difficulty explicit.

**Limitations**

- Difficulty proxies can encode bias.
- Benefits depend on the optimizer and budget.

**Time and space.** Sorting scores takes $O(n\log n)$ time and $O(n)$ index space. Each dense linear minibatch of size b costs $O(bp)$ and prediction costs $O(p)$ per row.

## 6. Experiment

Compare random, easy-first and hard-first schedules with equal update counts on a noisy training set.

Plot loss on the same validation examples at every stage, keeping the training budget fixed.

## 7. Problems for review

**1. How does curriculum differ from active learning?**

<details>
<summary>Worked solution</summary>

Curriculum schedules the use of available training examples. Active learning chooses which unknown labels to acquire.

</details>

**2. Reverse the difficulty proxy or shorten the budget. Which group receives too few updates?**

<details>
<summary>Worked solution</summary>

Examples introduced late can be undersampled. Track group exposure alongside validation loss.

</details>

[Open the problem set](../notebooks/11_curriculum_learning.ipynb) · [Active Learning](../notes/08_active_learning.md) · [Online Learning](../notes/09_online_learning.md) · [Continual Learning](../notes/10_continual_learning.md)

Further reading · [Wang et al. · Curriculum learning survey](https://arxiv.org/abs/2101.10382)

# 05.2g · Prioritized Experience Replay

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/17_prioritized_replay.md) · [Full lecture](../lectures/17_prioritized_replay.md) · [Problem set](../notebooks/17_prioritized_replay.ipynb)

### 1. The Big Picture (What & Why)

**What changes when a replay buffer favors surprises?**

One rare transition has a large prediction error. Sampling it more frequently may speed learning but also gives that row more influence.

- **What is it?** Prioritized replay samples stored transitions in proportion to a priority and optionally reweights their gradients.
- **Why use it?** Uniform replay can spend many updates on transitions already explained.
- **Real-world analogy.** Review difficult flashcards more frequently.
- **Best used for.** Off-policy learning with varied prediction errors.

### 2. How It Works (Intuition & Algorithm)

1. Add a small positive floor to each absolute TD error.
2. Draw indices proportionally and weight their loss.
3. Refresh visited priorities after computing new errors.

### 3. Visual / Diagram

~~~text
absolute TD errors
   |
   +--> sampling probabilities
   |
   +--> weighted mini-batch
   |
   +--> refresh priorities
~~~

![absolute TD errors → sampling probabilities → weighted mini-batch → refresh priorities](../diagrams/17_prioritized_replay.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $N$ | buffer size |
| $\delta_i$ | TD error |
| $p_i$ | positive sampling probability |
| $\alpha,\beta$ | priority and correction exponents |
| $g_i$ | per-row gradient |

$$
p_i=\frac{(|\delta_i|+\epsilon)^\alpha}{\sum_j(|\delta_j|+\epsilon)^\alpha},\qquad w_i=(Np_i)^{-\beta}\tag{1}
$$

$$
\hat g=B^{-1}\sum_{b=1}^B w_{i_b}g_{i_b}\tag{2}
$$

Fix the buffer and gradients, take $\epsilon>0$, and treat the weights as constants during differentiation. For $B$ independent draws with replacement, the expected batch estimate equals the expectation of one draw. At $\beta=1$ the probability cancels.

$$
E_p[w_i g_i]=\sum_i p_i g_i/(Np_i)=\frac1N\sum_i g_i.\tag{3}
$$

This equality uses unnormalized weights. For $\beta<1$ the expected update is $N^{-\beta}\sum_i p_i^{1-\beta}g_i$, generally biased for the uniform average.

#### Worked example

Find entry $(1,1)$ of **Biased mean** by pairing the first row of **Sampling law** with the first column of **Gradients**. Predict the output shape first.

![Sampling law times Gradients gives Biased mean.](../diagrams/matrix/17_prioritized_replay.svg)

$$
\begin{bmatrix}3/4&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\-2\end{bmatrix}=\begin{bmatrix}5/2\end{bmatrix}\tag{4}
$$

The first entry is $(3/4)(4) + (1/4)(-2)=5/2$. Prioritized sampling yields 2.5 instead of the uniform mean 1. Weights two thirds and two restore the mean.

**Key assumptions.** Every target row must have positive sampling probability for complete correction.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Priority exponent | sampling skew | uniform draws | narrow coverage |
| Correction exponent | reweighting | bias | large rare weights |

**Strengths**

- Revisits surprises
- Controllable bias

**Weaknesses**

- Priority bookkeeping
- Outlier sensitivity

**Time and space.** A sum tree uses $O(N)$ extra space and $O(\log N)$ per draw or refresh. Acting is unchanged.

### 6. Practical Checks & Companion Notebook

**Experiment.** Sweep the correction exponent. Compute the exact expected scalar gradient and compare with repeated sampled estimates.

**Sanity check.** The expected gradient should reach 1 at full correction. Check how much a rare negative sample contributes there.

[Open the problem set](../notebooks/17_prioritized_replay.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Common mistake.** Large errors may reflect irreducible noise.

**Self-test.** Why keep a positive floor even after a perfect prediction?

<details>
<summary>Worked solution</summary>

If a row has probability zero its gradient can never enter the estimator. A parameter update elsewhere may make that same row informative again.

</details>

**Related topics.** [Deep Q-Networks (DQN)](../notes/14_dqn.md) · [Rainbow DQN](../notes/18_rainbow.md)

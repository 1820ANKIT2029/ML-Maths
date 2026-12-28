# 07.3e · Direct Preference Optimization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/23_dpo.md) · [Lecture](../lectures/23_dpo.md) · [Notebook](../notebooks/23_dpo.ipynb)

### 1. The Big Picture (What & Why)

**Can a policy learn from ranked pairs without fitting a separate reward network?**

DPO compares how much a trainable policy improves the odds of a preferred answer over a rejected one relative to a reference. Both responses must correspond to the same prompt.

### 2. How It Works (Intuition & Algorithm)

~~~text
chosen and rejected
   |
   +--> sequence log ratios
   |
   +--> relative margin
   |
   +--> logistic loss
~~~

Score both completions under the current and frozen models. Form one log ratio per completion, subtract the rejected ratio from the chosen ratio and train that contrast as a binary preference.

### 3. Visual / Diagram

![chosen and rejected → sequence log ratios → relative margin → logistic loss](../diagrams/23_dpo.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $P,Q$ | n by 2 chosen and rejected sequence probabilities |
| $R$ | log ratios |
| $v$ | contrast column |
| $\beta$ | positive scale |
| $z$ | preference logits |
| $n$ | response pair count |
| $L$ | average preference loss |

$$
R=\log P-\log Q,\quad v=(1,-1)^\top,\qquad z=\beta Rv\tag{1}
$$

For the KL-regularized optimum, with positive probabilities, a reward equals $\beta\log(\pi/q)$ plus a prompt constant. Subtract two rewards to remove that constant. Applying the logistic comparison model gives

$$
L=\frac1n\sum_i\log(1+e^{-z_i}),\qquad \nabla_R L=-\frac{\beta}{n}\sigma(-z)v^\top\tag{2}
$$

For each margin, $d\log(1+e^{-z_i})/dz_i=-\sigma(-z_i)$. Substituting $dz_i=\beta\,dR_{i:}v$ gives the displayed matrix derivative. Holding $R$ fixed instead gives $\partial L/\partial\beta=-\sum_i (Rv)_i\sigma(-z_i)/n$. Badly ranked pairs have larger gradient magnitude. Sum completion log probabilities under teacher forcing and mask shared prompt tokens. Keep the reference fixed.

#### Worked example

Use **Log ratios** as the left matrix and **Contrast** as the right. Predict the shape of **Margins** and compute the top-left entry.

![Log ratios times Contrast gives Margins](../diagrams/matrix/23_dpo.svg)

$$
\begin{bmatrix}1/2&-1/2\\-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}1\\-2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (-1/2)(-1)=1$. The unscaled margins are one and −2. For positive scale the second pair conflicts with the observed preference.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Beta | relative margin scale | weak gradients near zero | rapid saturation |

**Strength.** Training uses a supervised pair loss.

**Assumptions and limitations.** Inconsistent reference tokenization distorts log ratios.

**Time and space.** After scoring $n$ pairs of length $T$, summation costs $O(nT)$ time and $O(n)$ accumulated ratios.

### 6. Practical Checks & Companion Notebook

**Experiment.** Check the derivative of mean logistic loss in the scale parameter with a centered difference.

**Sanity check.** The negative-margin pair becomes increasingly costly at large scale.

[Open the problem set](../notebooks/23_dpo.ipynb)

### 7. Interview / Exam One-Liners & Connections

**What loss occurs at the reference?**

<details>
<summary>Worked answer</summary>

All log ratios vanish, so the pair probability is one half and each loss is $\log2$.

</details>

**Related topics.** [Reinforcement Learning from Human Feedback](../notes/22_rlhf.md) · [PPO for RLHF](../notes/24_ppo_rlhf.md)

Further reading · [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)

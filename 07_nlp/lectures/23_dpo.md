# 07.3e · Direct Preference Optimization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/23_dpo.md) · [Lecture](../lectures/23_dpo.md) · [Notebook](../notebooks/23_dpo.ipynb)

**Syllabus coverage.** DPO

## 1. Can a policy learn from ranked pairs without fitting a separate reward network?

DPO compares how much a trainable policy improves the odds of a preferred answer over a rejected one relative to a reference. Both responses must correspond to the same prompt.

![chosen and rejected → sequence log ratios → relative margin → logistic loss](../diagrams/23_dpo.svg)

Score both completions under the current and frozen models. Form one log ratio per completion, subtract the rejected ratio from the chosen ratio and train that contrast as a binary preference.

## 2. From the model to the equation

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

## 3. A worked example

Use **Log ratios** as the left matrix and **Contrast** as the right. Predict the shape of **Margins** and compute the top-left entry.

![Log ratios times Contrast gives Margins](../diagrams/matrix/23_dpo.svg)

$$
\begin{bmatrix}1/2&-1/2\\-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}1\\-2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (-1/2)(-1)=1$. The unscaled margins are one and −2. For positive scale the second pair conflicts with the observed preference.

## 4. What loss occurs at the reference?

All log ratios vanish, so the pair probability is one half and each loss is $\log2$.

### How does a common response shift affect DPO?

Adding the same constant $c$ to both log ratios gives $(R_1+c)-(R_2+c)=R_1-R_2$. The pair loss cannot distinguish two policies purely by a common shift in the scored pair relative to other responses.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Beta | relative margin scale | weak gradients near zero | rapid saturation |

**Strength.** Training uses a supervised pair loss.

**Assumptions and limitations.** Inconsistent reference tokenization distorts log ratios.

**Time and space.** After scoring $n$ pairs of length $T$, summation costs $O(nT)$ time and $O(n)$ accumulated ratios.

## 6. Experiment

Check the derivative of mean logistic loss in the scale parameter with a centered difference.

<details>
<summary>Interpret the diagnostic</summary>

The negative-margin pair becomes increasingly costly at large scale.

</details>

## 7. Problem set

1. What loss occurs at the reference?
2. Use **Log ratios** as the left matrix and **Contrast** as the right. Predict the shape of **Margins** and compute the top-left entry.
3. Check the derivative of mean logistic loss in the scale parameter with a centered difference.

[Open the problem set](../notebooks/23_dpo.ipynb) · [Reinforcement Learning from Human Feedback](../notes/22_rlhf.md) · [PPO for RLHF](../notes/24_ppo_rlhf.md)

Further reading · [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)

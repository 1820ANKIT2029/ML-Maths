# 05.2j · IQN (Implicit Quantile Networks)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/20_iqn.md) · [Full lecture](../lectures/20_iqn.md) · [Problem set](../notebooks/20_iqn.ipynb)

## 1. Can one network learn every percentile of a return?

A dispatcher cares about the worst tenth of delivery outcomes as well as the average. Choosing a return grid in advance is difficult.

An implicit quantile network predicts a return given a state, an action and a sampled probability level. Sampling quantile levels avoids fixed endpoints and permits different risk summaries at decision time.

![sample levels → condition network → pair target samples → weight residuals](../diagrams/20_iqn.svg)

## 2. Mathematical formulation

| Symbol | Meaning and shape |
|---|---|
| $\tau_i$ | current quantile level |
| $q_i$ | network output at that level |
| $y_j$ | sampled Bellman target |
| $U$ | matrix of pairwise errors |
| $\kappa$ | Huber threshold |

$$
U=\mathbf1 y^\top-q\mathbf1^\top,\qquad y_j=r+\gamma(1-d)q_{\rm target}(\tau'_j)\tag{1}
$$

$$
L=\frac{1}{IJ}\sum_{i,j}|\tau_i-\mathbf1[U_{ij}<0]|\,H_\kappa(U_{ij})/\kappa\tag{2}
$$

The batch uses $I$ predicted and $J$ target levels. The target action is chosen by estimated mean. For reward $r$ and terminal flag $d$, the bootstrap vanishes on termination. Huber loss is $u^2/2$ up to absolute error $\kappa$ and $\kappa(|u|-\kappa/2)$ beyond.

For $\kappa>0$, $H_\kappa(u)/\kappa\to|u|$ as $\kappa\downarrow0$. In this absolute-loss limit an underestimate costs weight $\tau$ while an overestimate costs $1-\tau$. For an integrable target $Y$ with continuous CDF $F$, the derivative with respect to $q$ is $1-\tau$ when $Y<q$ and $-\tau$ when $Y>q$. Both slopes are bounded and ties have probability zero, so averaging gives

$$
(1-\tau)F(q)-\tau(1-F(q))=F(q)-\tau.\tag{3}
$$

For $0<\tau<1$ this derivative is nondecreasing and any zero minimizes the loss. With atoms, the left and right derivatives are $F(q^-)-\tau$ and $F(q)-\tau$, so optimality requires $F(q^-)\le\tau\le F(q)$. Finite Huber smoothing can shift the optimum, with the size of the shift depending on the distribution and threshold.

## 3. A worked example

Find entry $(1,1)$ of **Risk summaries** by pairing the first row of **Sample weights** with the first column of **Quantile outputs**. Predict the output shape first.

![Sample weights times Quantile outputs gives Risk summaries.](../diagrams/matrix/20_iqn.svg)

$$
\begin{bmatrix}1/4&1/4&1/4&1/4\\1/2&1/2&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}-3\\1\\2\\4\end{bmatrix}=\begin{bmatrix}1\\-1\end{bmatrix}\tag{4}
$$

The first entry is $(1/4)(-3) + (1/4)(1) + (1/4)(2) + (1/4)(4)=1$. The mean of four equally spaced midpoint samples is 1. Averaging only the lower half gives −1. These are quadrature estimates of two different summaries.

## 4. Why does a uniformly sampled quantile recover the mean?

Define $F^{-1}(u)=\inf\{x:F(x)\ge u\}$ for $0<u<1$. Monotonicity and right continuity give $F^{-1}(u)\le x$ exactly when $u\le F(x)$, even at atoms. Thus $P(F^{-1}(U)\le x)=P(U\le F(x))=F(x)$ for uniform $U$. The sampled value therefore has the original distribution and its expectation agrees whenever integrable.

### How does the quantile objective become a matrix calculation?

Stack current predictions $q$ and target draws $y$ in columns. For $U_{ij}=y_j-q_i$, set $W_{ij}=|\tau_i-\mathbf1[U_{ij}<0]|$. Away from a kink the derivative of Huber loss is the residual clipped at the threshold.

$$
\nabla_q L=-\frac{(W\odot\operatorname{clip}(U,-\kappa,\kappa))\mathbf1}{IJ\kappa}.\tag{5}
$$

The minus sign comes from differentiating the residual in its prediction. Each row is one quantile's comparison against every target sample. Reversing the residual without changing the indicator swaps the asymmetry.

## 5. From the equations to a decision

1. Draw uniform probability levels and embed them alongside state features.
2. Form Bellman targets from independent successor levels.
3. Minimize the pairwise quantile Huber loss and average samples for an expected score.

**Conditions.** Use independent target levels and enough samples for stable action comparisons.

**Failure mode.** Unconstrained networks can predict crossing quantiles.

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Quantile samples | Monte Carlo precision | noisy ranking | quadratic pairing cost |
| Huber threshold | smoothing | abrupt derivative changes | biased quantiles |

**Strengths**

- No fixed support
- Flexible risk summaries

**Weaknesses**

- Sample variance
- Quantile crossing

**Time and space.** Pairwise errors use $O(IJ)$ time and space per transition. Scoring $m$ actions at $I$ levels costs $O(Im)$ outputs plus network computation.

## 6. Experiment

Fit a small quantile network for a single terminal state with uniform returns. Check the predicted curve against the known inverse CDF.

<details>
<summary>Interpret the comparison</summary>

This isolates the distributional loss. Uniform returns on minus one to one give an exact line. Look for smoothing near the endpoints.

</details>

## 7. Problem set

1. Why does a uniformly sampled quantile recover the mean?
2. Find entry $(1,1)$ of **Risk summaries** by pairing the first row of **Sample weights** with the first column of **Quantile outputs**. Predict the output shape first.
3. Fit a small quantile network for a single terminal state with uniform returns. Check the predicted curve against the known inverse CDF.
4. How does the quantile objective become a matrix calculation? Derive the result independently and compare it with section 4.

[Work through the calculations](../notebooks/20_iqn.ipynb) · [C51 (Distributional RL)](../notes/19_c51.md) · [Soft Actor-Critic (SAC)](../notes/25_sac.md)

Further reading · [Research paper](https://arxiv.org/abs/1806.06923)

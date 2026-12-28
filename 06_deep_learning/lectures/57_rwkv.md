# 06.8e · RWKV

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/57_rwkv.md) · [Full lecture](../lectures/57_rwkv.md) · [Problem set](../notebooks/57_rwkv.ipynb)

**Syllabus coverage.** RWKV

## 1. Can a weighted history be updated with constant memory?

A recent measurement may be reliable or noisy. A useful summary should account for both its age and its importance.

RWKV combines recurrent time mixing with a separate channel-mixing path. A simplified early-style weighted key-value recurrence maintains decayed running sums.

![key and value → decay past sums → normalize read → receptance gate](../diagrams/57_rwkv.svg)

## 2. Mathematical formulation

Accumulate decayed values and their weights in separate vectors. Divide to form a weighted average and apply a learned gate to the result.

| Symbol | Meaning and shape |
|---|---|
| $K,V$ | T by d key and value rows |
| $a,b$ | running numerator and denominator |
| $\lambda$ | per-channel retention in $[0,1]$ |
| $r_t$ | receptance logits |
| $k_t,v_t$ | key and value columns at time t |
| $\sigma,\oslash$ | logistic sigmoid and elementwise division |

$$
a_t=\lambda\odot a_{t-1}+e^{k_t}\odot v_t,\qquad b_t=\lambda\odot b_{t-1}+e^{k_t}\tag{1}
$$

Start both accumulators at zero. The quotient is coordinatewise. Suppressing the current-token bonus and additional projections makes the weighted average explicit.

$$
y_t=\sigma(r_t)\odot(a_t\oslash b_t)\tag{2}
$$

Unroll the numerator to obtain weights $\lambda^{t-j}\odot e^{k_j}$. The denominator accumulates the same weights without values. Subtract a shared log scale before exponentiating in long sequences. Later versions use different state parameterizations.

**Key assumptions.** The normalized accumulator needs a positive denominator. Long sequences or large keys may require rescaling to keep exponentials finite.

## 3. A worked example

Find entry $(1,1)$ of **History means** by pairing the first row of **Normalized time weights** with the first column of **Values**. Predict the output shape first.

![Normalized time weights times Values gives History means.](../diagrams/matrix/57_rwkv.svg)

$$
\begin{bmatrix}1&0\\1/3&2/3\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\5\end{bmatrix}=\begin{bmatrix}2\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(5)=2$. With identical keys and retention .5 the second average is 4. The gate can then attenuate it.

## 4. What happens if every key increases by the same constant?

Both sums acquire a factor $e^c$ from zero initialization. It cancels in the ratio. A stable implementation can exploit the invariance provided old accumulators are rescaled consistently.

### How does a large key compete with recency?

Compare an older key $k_1$ with a newer key $k_2$ two steps later in one channel. The value coefficients share their denominator.

$$
\frac{w_1}{w_2}=\lambda^2 e^{k_1-k_2}.\tag{4}
$$

With $\lambda=1/2$ a key advantage of $\log4$ exactly offsets two steps of decay. The receptance gate then scales the whole channel.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Decay | history duration | short memory | stale features |

**Strength.** Recurrent decoding uses bounded state.

**Limitation.** A weighted summary cannot retrieve arbitrary old values independently.

**Time and space.** This simplified recurrence costs $O(Td)$ work and $O(d)$ persistent memory, excluding channel projections.

## 6. Experiment

Compare explicit decayed attention weights with the streaming numerator and denominator. Vary a token key while holding values fixed.

<details>
<summary>Interpret the result</summary>

The two calculations must agree. This tests the scalar time-mixing core only.

</details>

## 7. Problem set

1. What happens if every key increases by the same constant?
2. Find entry $(1,1)$ of **History means** by pairing the first row of **Normalized time weights** with the first column of **Values**. Predict the output shape first.
3. Compare explicit decayed attention weights with the streaming numerator and denominator. Vary a token key while holding values fixed.

[Work through the calculations](../notebooks/57_rwkv.ipynb) · [Vanilla RNN](../notes/24_rnn.md) · [RetNet](../notes/58_retnet.md)

Further reading · [Research paper · arXiv 2305.13048](https://arxiv.org/abs/2305.13048)

# 06.8e · RWKV

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/57_rwkv.md) · [Full lecture](../lectures/57_rwkv.md) · [Problem set](../notebooks/57_rwkv.ipynb)

### 1. The Big Picture (What & Why)

**Can a weighted history be updated with constant memory?**

A recent measurement may be reliable or noisy. A useful summary should account for both its age and its importance.

RWKV combines recurrent time mixing with a separate channel-mixing path. A simplified early-style weighted key-value recurrence maintains decayed running sums.

### 2. How It Works (Intuition & Algorithm)

Accumulate decayed values and their weights in separate vectors. Divide to form a weighted average and apply a learned gate to the result.

~~~text
key and value
   |
   +--> decay past sums
   |
   +--> normalize read
   |
   +--> receptance gate
~~~

### 3. Visual / Diagram

![key and value → decay past sums → normalize read → receptance gate](../diagrams/57_rwkv.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **History means** by pairing the first row of **Normalized time weights** with the first column of **Values**. Predict the output shape first.

![Normalized time weights times Values gives History means.](../diagrams/matrix/57_rwkv.svg)

$$
\begin{bmatrix}1&0\\1/3&2/3\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\5\end{bmatrix}=\begin{bmatrix}2\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(5)=2$. With identical keys and retention .5 the second average is 4. The gate can then attenuate it.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Decay | history duration | short memory | stale features |

**Strength.** Recurrent decoding uses bounded state.

**Limitation.** A weighted summary cannot retrieve arbitrary old values independently.

**Time and space.** This simplified recurrence costs $O(Td)$ work and $O(d)$ persistent memory, excluding channel projections.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare explicit decayed attention weights with the streaming numerator and denominator. Vary a token key while holding values fixed.

**Sanity check.** The two calculations must agree. This tests the scalar time-mixing core only.

[Open the problem set](../notebooks/57_rwkv.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** What happens if every key increases by the same constant?

<details>
<summary>Worked argument</summary>

Both sums acquire a factor $e^c$ from zero initialization. It cancels in the ratio. A stable implementation can exploit the invariance provided old accumulators are rescaled consistently.

</details>

**Related topics.** [Vanilla RNN](../notes/24_rnn.md) · [RetNet](../notes/58_retnet.md)

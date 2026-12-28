# 06.8f · RetNet

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/58_retnet.md) · [Full lecture](../lectures/58_retnet.md) · [Problem set](../notebooks/58_retnet.ipynb)

### 1. The Big Picture (What & Why)

**How can a causal attention-like sum become a matrix recurrence?**

Storing every old key may be unnecessary when the weighting rule distributes over a sum.

RetNet uses decayed bilinear interactions. Its retention core admits parallel, recurrent and chunkwise formulations.

### 2. How It Works (Intuition & Algorithm)

Write a key–value outer product to a decaying matrix. Query its rows to read the weighted history without retaining each pair separately.

~~~text
queries and keys
   |
   +--> decayed outer products
   |
   +--> matrix state
   |
   +--> query readout
~~~

### 3. Visual / Diagram

![queries and keys → decayed outer products → matrix state → query readout](../diagrams/58_retnet.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Q,K$ | T by d rows |
| $V$ | T by v values |
| $S_t$ | d by v memory |
| $D$ | causal decay matrix |
| $\gamma$ | retention in $(0,1]$ |
| $q_t,k_t,v_t$ | query, key and value rows written as columns |

$$
Y=(QK^\top\odot D)V,\qquad D_{tj}=\mathbf1[j\le t]\gamma^{t-j}\tag{1}
$$

For one row move the query outside the sum over earlier positions. Each key column times a value row contributes an outer product. Initialize the state to zero.

$$
S_t=\gamma S_{t-1}+k_tv_t^\top,\qquad y_t^\top=q_t^\top S_t\tag{2}
$$

Iterating from $S_0=0$ gives $S_t=\sum_{j=1}^t\gamma^{t-j}k_jv_j^\top$. Left multiplication by $q_t^\top$ therefore yields $\sum_{j=1}^t\gamma^{t-j}(q_t^\top k_j)v_j^\top$, exactly row $t$ of the parallel expression. Multiple heads can use different decay rates. This derivation isolates retention before model-specific rotation, gating and normalization.

**Key assumptions.** Parallel and recurrent retention agree when both use the same causal decay and initial state. Compare them before applying extra normalization.

#### Worked example

Find entry $(1,1)$ of **Readouts** by pairing the first row of **Decay matrix** with the first column of **Unit-key values**. Predict the output shape first.

![Decay matrix times Unit-key values gives Readouts.](../diagrams/matrix/58_retnet.svg)

$$
\begin{bmatrix}1&0&0\\1/2&1&0\\1/4&1/2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\\1\end{bmatrix}=\begin{bmatrix}2\\5\\7/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(4) + (0)(1)=2$. With scalar keys and queries equal to one the outputs are 2, 5 and 3.5. There is no softmax denominator.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Decay | effective timescale | lost context | accumulated magnitude |

**Strength.** Several equivalent execution orders.

**Limitation.** The state can be large when both head dimensions grow.

**Time and space.** A sequential core takes $O(Tdv)$ work and $O(dv)$ state. Explicit parallel scores need $O(T^2)$ memory.

### 6. Practical Checks & Companion Notebook

**Experiment.** Implement parallel and recurrent retention with random matrices. Compare every output component and plot the first.

**Sanity check.** The triangular mask must exclude future values. Applying softmax would invalidate the equality.

[Open the problem set](../notebooks/58_retnet.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** How can an entire chunk be summarized for the next one?

<details>
<summary>Worked argument</summary>

For chunk length $b$, its last state equals $\gamma^b S_{\rm in}+\sum_{j=1}^b\gamma^{b-j}k_jv_j^\top$. Compute the second term locally. The first is all dependence on previous chunks.

</details>

**Related topics.** [Attention Mechanisms](../notes/33_attention.md) · [RWKV](../notes/57_rwkv.md)

# 06.3e · Bidirectional RNN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/28_bidirectional_rnn.md) · [Full lecture](../lectures/28_bidirectional_rnn.md) · [Problem set](../notebooks/28_bidirectional_rnn.ipynb)

### 1. The Big Picture (What & Why)

**Can a future word change the interpretation of an earlier one?**

The word bank is ambiguous until the next phrase mentions a river or a loan.

A bidirectional network reads the same sequence in both orders and joins states at matching positions.

### 2. How It Works (Intuition & Algorithm)

Run one recurrence from each end of a complete sequence. Align the state rows at their original positions before combining the two directions.

~~~text
input sequence
   |
   +--> forward and reverse scans
   |
   +--> align indices
   |
   +--> concatenate
~~~

### 3. Visual / Diagram

![input sequence → forward and reverse scans → align indices → concatenate](../diagrams/28_bidirectional_rnn.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | T token rows |
| $F,B$ | T by h directional states |
| $W$ | 2h by k readout |
| $Z$ | position scores |
| $f,g$ | forward and backward update functions |
| $W_f,W_b$ | directional blocks of the readout |

$$
F_t=f(X_t,F_{t-1}),\quad B_t=g(X_t,B_{t+1})\tag{1}
$$

Use separate transition parameters for the two directions. Reverse the reverse-scan outputs back into their original positions before joining.

$$
Z=[F,B]W=FW_f+BW_b\tag{2}
$$

Partition $W$ into two row blocks. Each logit then sums evidence from the prefix and suffix. Both scans include the current observation. For prediction before future data arrive, the suffix is unavailable.

**Key assumptions.** The complete input sequence must be available at prediction time. Both directions should ignore padded steps.

#### Worked example

Find entry $(1,1)$ of **Contrast** by pairing the first row of **Aligned states** with the first column of **Readout**. Predict the output shape first.

![Aligned states times Readout gives Contrast.](../diagrams/matrix/28_bidirectional_rnn.svg)

$$
\begin{bmatrix}1&6\\3&5\\6&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}-5\\-2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (6)(-1)=-5$. Prefix and suffix sums of $(1,2,3)$ give contrasts −5, −2 and 3. The second suffix includes 2 and 3.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Directional width | context capacity | weak representation | large joined state |

**Strength.** Uses both sides of observed context.

**Limitation.** Cannot directly provide causal forecasts.

**Time and space.** Two scans take $O(Th(d+h))$ time for input width $d$ and $O(Th)$ aligned storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Perturb only the final token. Compare changes in prefix and suffix states.

**Sanity check.** The early prefix states must remain unchanged. A suffix-dependent score may change everywhere.

[Open the problem set](../notebooks/28_bidirectional_rnn.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why can a chronological train/test split still give a misleading score?

<details>
<summary>Worked argument</summary>

If the output at time $t$ uses $B_t$, it can depend on future features within the same test sequence. A forecast must restrict the computational graph at every prediction time, even within a correctly split dataset.

</details>

**Related topics.** [Vanilla RNN](../notes/24_rnn.md) · [Encoder-Only Transformers](../notes/36_encoders.md)

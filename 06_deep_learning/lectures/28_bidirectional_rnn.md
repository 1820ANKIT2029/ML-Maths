# 06.3e · Bidirectional RNN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/28_bidirectional_rnn.md) · [Full lecture](../lectures/28_bidirectional_rnn.md) · [Problem set](../notebooks/28_bidirectional_rnn.ipynb)

**Syllabus coverage.** Bidirectional RNN

## 1. Can a future word change the interpretation of an earlier one?

The word bank is ambiguous until the next phrase mentions a river or a loan.

A bidirectional network reads the same sequence in both orders and joins states at matching positions.

![input sequence → forward and reverse scans → align indices → concatenate](../diagrams/28_bidirectional_rnn.svg)

## 2. Mathematical formulation

Run one recurrence from each end of a complete sequence. Align the state rows at their original positions before combining the two directions.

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

## 3. A worked example

Find entry $(1,1)$ of **Contrast** by pairing the first row of **Aligned states** with the first column of **Readout**. Predict the output shape first.

![Aligned states times Readout gives Contrast.](../diagrams/matrix/28_bidirectional_rnn.svg)

$$
\begin{bmatrix}1&6\\3&5\\6&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}-5\\-2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (6)(-1)=-5$. Prefix and suffix sums of $(1,2,3)$ give contrasts −5, −2 and 3. The second suffix includes 2 and 3.

## 4. Why can a chronological train/test split still give a misleading score?

If the output at time $t$ uses $B_t$, it can depend on future features within the same test sequence. A forecast must restrict the computational graph at every prediction time, even within a correctly split dataset.

### Can the backward state see the next word?

Use scalar linear recurrences with unit coefficients and zero boundaries. Let the two representations at position $t$ be prefix and suffix sums.

$$
F_t=\sum_{j\le t}x_j,\quad B_t=\sum_{j\ge t}x_j,\quad F_t+B_t-x_t=\sum_j x_j.\tag{4}
$$

A token classifier can access the entire sequence. If the goal is to predict $x_{t+1}$ online, the backward sum already includes that target.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Directional width | context capacity | weak representation | large joined state |

**Strength.** Uses both sides of observed context.

**Limitation.** Cannot directly provide causal forecasts.

**Time and space.** Two scans take $O(Th(d+h))$ time for input width $d$ and $O(Th)$ aligned storage.

## 6. Experiment

Perturb only the final token. Compare changes in prefix and suffix states.

<details>
<summary>Interpret the result</summary>

The early prefix states must remain unchanged. A suffix-dependent score may change everywhere.

</details>

## 7. Problem set

1. Why can a chronological train/test split still give a misleading score?
2. Find entry $(1,1)$ of **Contrast** by pairing the first row of **Aligned states** with the first column of **Readout**. Predict the output shape first.
3. Perturb only the final token. Compare changes in prefix and suffix states.

[Work through the calculations](../notebooks/28_bidirectional_rnn.ipynb) · [Vanilla RNN](../notes/24_rnn.md) · [Encoder-Only Transformers](../notes/36_encoders.md)

Further reading · [Research paper · arXiv 1409.0473](https://arxiv.org/abs/1409.0473)

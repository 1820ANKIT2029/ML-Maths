# 09.3j · S-Mamba

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/26_s_mamba.md) · [Lecture](../lectures/26_s_mamba.md) · [Notebook](../notebooks/26_s_mamba.ipynb)

**Syllabus coverage.** S-Mamba

## 1. What if a sequence model scans sensors instead of dates?

S-Mamba embeds each variable's history as a token. Bidirectional selective state-space layers exchange information across variables. A feed-forward path learns temporal dependencies from the historical representation.

![S-Mamba · Forward scan and Reverse scan](../diagrams/26_s_mamba.svg)

These illustrative impulses enter at opposite ends of a variable list. The horizontal axis is not time.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | T times by C variables |
| $E$ | T by d projection |
| $Z$ | C variable tokens |
| $h_j$ | scan state at variable j |
| $A_j,B_j$ | input-dependent transition and write matrices |

$$
Z=X^\top E,\qquad h_j=A_j h_{j-1}+B_j z_j\tag{1}
$$

Here $z_j$ is one token written as a column. A second scan runs from C to one. Align the two outputs by variable before combining. Substitute twice to expose how an earlier variable can affect a later one.

$$
h_3=A_3A_2A_1h_0+A_3A_2B_1z_1+A_3B_2z_2+B_3z_3\tag{2}
$$

A token changes both its contribution and the selective maps. The displayed recurrence isolates propagation. Train the full temporal and variable mixer on future target rows. Bidirectionality across available variables is compatible with forecasting if all their timestamps are eligible.

## 3. A worked example

Multiply **Temporal projection inputs** by **History weights**. Predict the dimensions of **Variable tokens** and compute its top-left entry.

![Temporal projection inputs times History weights gives Variable tokens](../diagrams/matrix/26_s_mamba.svg)

$$
\begin{bmatrix}1&2&3\\2&0&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\3/10\\1/2\end{bmatrix}=\begin{bmatrix}23/10\\12/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/5) + (2)(3/10) + (3)(1/2)=23/10$. Two histories of length three become scalar tokens 2.3 and 2.4. Their interaction comes after compression.

### Does scanning both directions remove order sensitivity?

Use a scalar transition of one half, unit input gain and zero initial state. Average left-to-right and right-to-left passes at the center of a three-token sequence.

$$
m_2=\tfrac12[(z_2+0.5z_1)+(z_2+0.5z_3)]=z_2+0.25(z_1+z_3)\tag{4}
$$

The center treats its two neighbors equally. For a longer sequence, more distant tokens receive smaller weights. Arbitrary reordering changes distances even in this symmetric example.

## 4. Does scanning both directions ensure permutation equivariance?

No. Which variables are adjacent still changes after a permutation. Two directions do not average over all possible orders.

### What is the influence of the first variable on the third?

In the forward scan with scalar fixed transition 0.5 and unit write factors, the coefficient is $0.5^2=0.25$. Moving it beside the third variable raises this to 0.5. In the two-direction average used in the notebook, only one direction carries that off-diagonal contribution, so these weights become 0.125 and 0.25.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| State width | capacity of each scan | loss of information | higher memory |

**Strength.** Selective scans avoid a full variable attention table.

**Assumptions and limitations.** A scan can depend on variable order. Check robustness to reordered inputs.

**Time and space.** Embedding costs $O(CTd)$. A diagonal scan with fixed token width and state size costs linear time in C and constant streaming state per direction.

## 6. Experiment

Use a reduced bidirectional recurrence and reorder the sensor tokens. Undo the permutation before comparing outputs.

<details>
<summary>Worked solution</summary>

Order sensitivity may remain after the reverse scan. This lab isolates the scan rather than fitting a full network.

</details>

## 7. Problem set

1. Does scanning both directions ensure permutation equivariance?
2. What is the influence of the first variable on the third?
3. Use a reduced bidirectional recurrence and reorder the sensor tokens. Undo the permutation before comparing outputs.

[Open the problem set](../notebooks/26_s_mamba.ipynb) · [Time Series Transformers](../notes/20_temporal_transformers.md) · [LSTM, GRU and Bidirectional RNNs](../notes/17_recurrent_forecasting.md)

Further reading · [S-Mamba](https://arxiv.org/abs/2403.11144)

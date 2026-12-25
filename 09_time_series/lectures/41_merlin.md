# 09.5g · MERLIN · Discord Discovery Across Lengths

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/41_merlin.md) · [Lecture](../lectures/41_merlin.md) · [Notebook](../notebooks/41_merlin.ipynb)

**Syllabus coverage.** MERLIN

## 1. Which stretch of a recording has the least similar neighbor?

A discord is a subsequence whose nearest nonoverlapping match is unusually far away. MERLIN searches several lengths so a brief glitch and a long unusual shape can both be investigated.

![MERLIN · Discord Discovery Across Lengths · Short windows and Long windows](../diagrams/41_merlin.svg)

Look for the maximum within each curve. Raw distances can scale with length.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $m$ | subsequence length |
| $Z$ | matrix of standardized rows of length m |
| $\mu_i,\sigma_i$ | row mean and positive population standard deviation |
| $D_{ij}$ | distance between rows i and j |
| $d_i$ | nearest admissible distance |
| $r$ | pruning radius |

$$
Z_{ik}=(x_{i+k}-\mu_i)/\sigma_i,\quad D_{ij}^2=2m-2(ZZ^\top)_{ij},\qquad 0\le k<m\tag{1}
$$

Each normalized row has squared norm m. Expanding its squared distance to another row gives the Gram identity. Ignore constant windows or define a separate rule for them. Overlap can make a window its own nearly identical neighbor.

$$
d_i=\min_{j:\,|i-j|\ge m}D_{ij},\qquad i_m^*\in\arg\max_i d_i\tag{2}
$$

Require at least one admissible neighbor per scored row. A match closer than r proves that a row cannot achieve distance r. MERLIN uses a candidate pass and exact checks against eligible neighbors, lowering the radius if needed and using earlier lengths to guide the search. Later matches can change a past score, so this is retrospective.

## 3. A worked example

Multiply **Normalized rows** by **Transpose**. Predict the dimensions of **Gram matrix** and compute its top-left entry.

![Normalized rows times Transpose gives Gram matrix](../diagrams/matrix/41_merlin.svg)

$$
\begin{bmatrix}-1&1\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&1\\1&-1\end{bmatrix}=\begin{bmatrix}2&-2\\-2&2\end{bmatrix}\tag{3}
$$

The first entry is $(-1)(-1) + (1)(1)=2$. The dot product is minus two. For two disjoint windows of length two the squared distance is four minus twice negative two, or eight.

### Can a correlation serve as a distance shortcut?

Two population-standardized windows have dot product m times their correlation $\rho$. Substitute that identity into the squared-distance formula.

$$
D^2=2m(1-\rho),\qquad D/\sqrt m=\sqrt{2(1-\rho)}\tag{4}
$$

At correlation 0.5 the distance for length nine is three, while for length 25 it is five. The normalized distance is one in both cases. The nearest-neighbor distribution can still depend on length.

## 4. Why lower an unsuccessful radius?

If every row has a neighbor closer than the proposed radius, the largest nearest distance lies below that radius.

### What is the largest possible distance for a fixed m?

Both rows lie on the sphere of radius $\sqrt m$. Opposite rows attain the diameter $2\sqrt m$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Length range | durations searched | events missed | expensive search |

**Strength.** No anomaly labels or single known duration needed.

**Assumptions and limitations.** Repeated faults can be close matches. Standardization discards absolute level.

**Time and space.** For N windows at one length brute force costs $O(N^2m)$ time and $O(N^2+Nm)$ memory with a dense Gram matrix. Pruning can skip many comparisons.

## 6. Experiment

Build a small exhaustive reference for two lengths. Use it to check the target of a pruned search. Normalize distances by the square root of length for plotting.

<details>
<summary>Worked solution</summary>

Every selected match must be disjoint. Read peak starts together with their window lengths.

</details>

## 7. Problem set

1. Why lower an unsuccessful radius?
2. What is the largest possible distance for a fixed m?
3. Build a small exhaustive reference for two lengths. Use it to check the target of a pruned search. Normalize distances by the square root of length for plotting.

[Open the problem set](../notebooks/41_merlin.ipynb) · [Nearest-Neighbor Time Series Regression](../notes/16_knn.md) · [Spectral Residual Anomaly Detection](../notes/40_spectral_residual.md)

Further reading · [MERLIN discord search](https://www.aeon-toolkit.org/en/latest/api_reference/auto_generated/aeon.anomaly_detection.series.distance_based.MERLIN.html)

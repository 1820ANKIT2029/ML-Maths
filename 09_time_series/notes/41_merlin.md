# 09.5g · MERLIN · Discord Discovery Across Lengths

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/41_merlin.md) · [Lecture](../lectures/41_merlin.md) · [Notebook](../notebooks/41_merlin.ipynb)

### 1. The Big Picture (What & Why)

**Which stretch of a recording has the least similar neighbor?**

A discord is a subsequence whose nearest nonoverlapping match is unusually far away. MERLIN searches several lengths so a brief glitch and a long unusual shape can both be investigated.

### 2. How It Works (Intuition & Algorithm)

~~~text
Normalize each candidate subsequence
     |
     v
Prune windows with a nearby match
     |
     v
Verify surviving discords at each length
~~~

### 3. Visual / Diagram

![MERLIN · Discord Discovery Across Lengths · Short windows and Long windows](../diagrams/41_merlin.svg)

Look for the maximum within each curve. Raw distances can scale with length.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Normalized rows** by **Transpose**. Predict the dimensions of **Gram matrix** and compute its top-left entry.

![Normalized rows times Transpose gives Gram matrix](../diagrams/matrix/41_merlin.svg)

$$
\begin{bmatrix}-1&1\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&1\\1&-1\end{bmatrix}=\begin{bmatrix}2&-2\\-2&2\end{bmatrix}\tag{3}
$$

The first entry is $(-1)(-1) + (1)(1)=2$. The dot product is minus two. For two disjoint windows of length two the squared distance is four minus twice negative two, or eight.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Length range | durations searched | events missed | expensive search |

**Strength.** No anomaly labels or single known duration needed.

**Assumptions and limitations.** Repeated faults can be close matches. Standardization discards absolute level.

**Time and space.** For N windows at one length brute force costs $O(N^2m)$ time and $O(N^2+Nm)$ memory with a dense Gram matrix. Pruning can skip many comparisons.

### 6. Practical Checks & Companion Notebook

**Experiment.** Build a small exhaustive reference for two lengths. Use it to check the target of a pruned search. Normalize distances by the square root of length for plotting.

**Sanity check.** Every selected match must be disjoint. Read peak starts together with their window lengths.

[Open the problem set](../notebooks/41_merlin.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why lower an unsuccessful radius?**

<details>
<summary>Worked solution</summary>

If every row has a neighbor closer than the proposed radius, the largest nearest distance lies below that radius.

</details>

**Related topics.** [Nearest-Neighbor Time Series Regression](../notes/16_knn.md) · [Spectral Residual Anomaly Detection](../notes/40_spectral_residual.md)

Further reading · [MERLIN discord search](https://www.aeon-toolkit.org/en/latest/api_reference/auto_generated/aeon.anomaly_detection.series.distance_based.MERLIN.html)

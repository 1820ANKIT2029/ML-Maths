# 09.3h · TimesNet

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/24_timesnet.md) · [Lecture](../lectures/24_timesnet.md) · [Notebook](../notebooks/24_timesnet.ipynb)

**Syllabus coverage.** TimesNet

## 1. How can a one-dimensional trace reveal patterns within cycles and across cycles?

TimesNet reshapes a sequence into a grid for selected periods. Neighboring columns represent positions inside a cycle. Neighboring rows represent changes between cycles at the same phase.

![TimesNet · Observed and Previous cycle](../diagrams/24_timesnet.svg)

Rows of three values share a middle peak. The same phase rises by one between rows.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x$ | length T signal |
| $X_k$ | complex Fourier coefficient at bin k |
| $p_k$ | candidate period |
| $G$ | cycle grid |
| $a_k$ | spectral amplitude |

$$
X_k=\sum_{t=0}^{T-1}x_te^{-2\pi\mathrm i kt/T},\quad a_k=|X_k|,\qquad p_k=\lceil T/k\rceil\tag{1}
$$

A positive Fourier bin $k$ advances phase by $2\pi k/T$ per sample, giving a nominal cycle length $T/k$. This example rounds up to an integer grid width. When $k$ does not divide $T$, successive rows can drift in phase. For real input use the nonredundant bins through $\lfloor T/2\rfloor$. Exclude the zero-frequency mean, rank useful positive frequencies and pad to complete each grid. The same temporal convolution idea becomes a two-axis operation on phase and cycle.

$$
G_{ij}=x_{ip_k+j},\quad 0\le j<p_k,\qquad y=x+\sum_{k\in S}\operatorname{softmax}(a_S)_k z_k\tag{2}
$$

Here $S$ is the chosen bin set and $z_k$ restores transformed grid features to time order and original length. The formula illustrates a scalar block. Multichannel implementations aggregate amplitudes and learn feature transformations.

## 3. A worked example

Multiply **Cycle grid** by **Middle selector**. Predict the dimensions of **Same-phase values** and compute its top-left entry.

![Cycle grid times Middle selector gives Same-phase values](../diagrams/matrix/24_timesnet.svg)

$$
\begin{bmatrix}2&5&3\\3&6&4\\4&7&5\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\0\end{bmatrix}=\begin{bmatrix}5\\6\\7\end{bmatrix}\tag{3}
$$

The first entry is $(2)(0) + (5)(1) + (3)(0)=5$. The extracted column is 5, 6, 7. Adjacent entries in this column are three original time steps apart.

### Why use a two-dimensional grid?

With exact integer period p and zero-based row i and column j, a step down preserves the phase while a step right advances local time within the row.

$$
G_{i+1,j}-G_{i,j}=x_{t+p}-x_t,\qquad G_{i,j+1}-G_{i,j}=x_{t+1}-x_t,\quad t=ip+j\tag{4}
$$

For period 24, an interior vertical pair compares the same hour on successive days. An interior horizontal pair compares adjacent hours. Pad incomplete cycles carefully and trim padded predictions.

## 4. Why ignore bin zero?

It represents the sum of the samples and has no finite period under the ratio T divided by k.

### What happens to a length-ten record with period four?

Three rows of four require two padded cells. Remove padded outputs before calculating the task loss.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Period count | candidate grids | secondary cycles lost | spurious frequencies |

**Strength.** Separates shape within and between cycles.

**Assumptions and limitations.** A trend can dominate low frequencies. Infer periods only from visible history.

**Time and space.** Spectral selection costs $O(T\log T)$ and k fixed-width local grid passes cost roughly $O(kT)$ for bounded padding.

## 6. Experiment

Detect the dominant period of a synthetic series and compare each cycle's middle phase.

<details>
<summary>Worked solution</summary>

The main oscillation has period six. Extract the phase column using the selected period.

</details>

## 7. Problem set

1. Why ignore bin zero?
2. What happens to a length-ten record with period four?
3. Detect the dominant period of a synthetic series and compare each cycle's middle phase.

[Open the problem set](../notebooks/24_timesnet.ipynb) · [Fourier Features and Harmonic Regression](../notes/46_fourier.md) · [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md)

Further reading · [TimesNet](https://arxiv.org/abs/2210.02186)

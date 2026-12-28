# 09.6c · Empirical Mode Decomposition and EEMD

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/44_emd.md) · [Lecture](../lectures/44_emd.md) · [Notebook](../notebooks/44_emd.ipynb)

**Syllabus coverage.** EMD / EEMD

## 1. Can we separate oscillations whose frequency changes over time?

EMD builds local upper and lower envelopes and repeatedly removes their midpoint. The oscillatory components are inferred from extrema. Ensemble EMD repeats the procedure with added noise to reduce mixing of scales.

![Empirical Mode Decomposition and EEMD · Signal and Envelope midpoint](../diagrams/44_emd.svg)

Subtracting the local midpoint leaves an oscillation around zero. A single subtraction may still leave an asymmetric waveform.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $h$ | current length n candidate |
| $u,l$ | upper and lower spline envelopes |
| $c_k$ | intrinsic mode function number k |
| $r_K$ | residual after K extractions |
| $B$ | ensemble size |
| $\sigma$ | added noise scale |

$$
h^{(j+1)}=h^{(j)}-\tfrac12(u^{(j)}+l^{(j)}),\qquad x=\sum_{k=1}^{K}c_k+r_K\tag{1}
$$

Start with the current residual and sift until the envelope mean is near zero and counts of extrema and zero crossings differ by at most one. Accept the candidate as an IMF and subtract it from the residual. Stop when too few extrema remain. Starting at $r_0=x$, sum $r_{k-1}-r_k=c_k$ over $k$ to obtain $x-r_K=\sum_k c_k$.

$$
h^{(j+1)}=\left[I-\tfrac12(U_j+L_j)\right]h^{(j)},\qquad \bar c_k=\frac1B\sum_{b=1}^B c_k(x+\sigma\epsilon_b)\tag{2}
$$

With fixed extrema and linear spline boundary conditions, interpolation matrices $U_j,L_j$ map samples to envelopes. Extrema change with h so the full algorithm is nonlinear. EEMD averages corresponding modes across independent unit-scale noise draws $\epsilon_b$. Mode alignment and boundary behavior require inspection. A finite ensemble can leave noise.

## 3. A worked example

Multiply **Envelope mean** by **Samples**. Predict the dimensions of **Local midpoint** and compute its top-left entry.

![Envelope mean times Samples gives Local midpoint](../diagrams/matrix/44_emd.svg)

$$
\begin{bmatrix}1/2&1/2&0\\1/4&1/2&1/4\\0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\4\\2\end{bmatrix}=\begin{bmatrix}2\\5/2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(0) + (1/2)(4) + (0)(2)=2$. For this simplified pair of linearly interpolated envelopes the midpoint is (2, 2.5, 3). Subtraction leaves (-2, 1.5, -1). Only the midpoint operation is illustrated.

### Does additive reconstruction preserve energy?

Suppose one IMF c and remainder r satisfy $x=c+r$. Take an inner product of both sides with themselves.

$$
\|x\|^2=\|c\|^2+\|r\|^2+2c^\top r\tag{4}
$$

For a dot product of three the energy exceeds the separate squared norms by six. Exact additive reconstruction alone does not imply the orthogonality of a wavelet basis.

## 4. Is a small reconstruction error proof of meaningful modes?

No. The residual is defined by subtraction. Inspect mode spectra, envelope symmetry and stability across endpoints as well.

### What happens to independent additive noise averaged over 100 realizations?

For 100 independent noise samples of variance $\sigma^2$, the average has variance $100\sigma^2/100^2=\sigma^2/100$. Its standard deviation falls by a factor of ten. Nonlinear mode extraction prevents assuming the same exact reduction for every IMF.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Ensemble size | noise averaging | residual noise | slow decomposition |

**Strength.** Adapts to local oscillation scales.

**Assumptions and limitations.** Similar frequencies can mix and future extrema can revise earlier envelopes.

**Time and space.** With J sifts per mode and linear spline solves the cost is $O(BKJn)$ and running mode sums need $O(Kn)$ space.

## 6. Experiment

Perform one cubic-spline sift on a slow trend plus a changing oscillation. Pin both envelopes to the signal at the endpoints as an explicit boundary convention.

<details>
<summary>Worked solution</summary>

The sift and midpoint must sum to the input. Check the artificial zeros at both ends.

</details>

## 7. Problem set

1. Is a small reconstruction error proof of meaningful modes?
2. What happens to independent additive noise averaged over 100 realizations?
3. Perform one cubic-spline sift on a slow trend plus a changing oscillation. Pin both envelopes to the signal at the endpoints as an explicit boundary convention.

[Open the problem set](../notebooks/44_emd.ipynb) · [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md) · [Discrete Wavelet Transform](../notes/45_wavelet.md)

Further reading · [Ensemble EMD](https://pyemd.readthedocs.io/en/latest/eemd.html)

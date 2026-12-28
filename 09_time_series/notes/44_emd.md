# 09.6c · Empirical Mode Decomposition and EEMD

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/44_emd.md) · [Lecture](../lectures/44_emd.md) · [Notebook](../notebooks/44_emd.ipynb)

### 1. The Big Picture (What & Why)

**Can we separate oscillations whose frequency changes over time?**

EMD builds local upper and lower envelopes and repeatedly removes their midpoint. The oscillatory components are inferred from extrema. Ensemble EMD repeats the procedure with added noise to reduce mixing of scales.

### 2. How It Works (Intuition & Algorithm)

~~~text
Interpolate through maxima and minima
     |
     v
Subtract the envelope midpoint until an IMF emerges
     |
     v
Remove that mode and sift the remainder
~~~

### 3. Visual / Diagram

![Empirical Mode Decomposition and EEMD · Signal and Envelope midpoint](../diagrams/44_emd.svg)

Subtracting the local midpoint leaves an oscillation around zero. A single subtraction may still leave an asymmetric waveform.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Envelope mean** by **Samples**. Predict the dimensions of **Local midpoint** and compute its top-left entry.

![Envelope mean times Samples gives Local midpoint](../diagrams/matrix/44_emd.svg)

$$
\begin{bmatrix}1/2&1/2&0\\1/4&1/2&1/4\\0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\4\\2\end{bmatrix}=\begin{bmatrix}2\\5/2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(0) + (1/2)(4) + (0)(2)=2$. For this simplified pair of linearly interpolated envelopes the midpoint is (2, 2.5, 3). Subtraction leaves (-2, 1.5, -1). Only the midpoint operation is illustrated.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Ensemble size | noise averaging | residual noise | slow decomposition |

**Strength.** Adapts to local oscillation scales.

**Assumptions and limitations.** Similar frequencies can mix and future extrema can revise earlier envelopes.

**Time and space.** With J sifts per mode and linear spline solves the cost is $O(BKJn)$ and running mode sums need $O(Kn)$ space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Perform one cubic-spline sift on a slow trend plus a changing oscillation. Pin both envelopes to the signal at the endpoints as an explicit boundary convention.

**Sanity check.** The sift and midpoint must sum to the input. Check the artificial zeros at both ends.

[Open the problem set](../notebooks/44_emd.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is a small reconstruction error proof of meaningful modes?**

<details>
<summary>Worked solution</summary>

No. The residual is defined by subtraction. Inspect mode spectra, envelope symmetry and stability across endpoints as well.

</details>

**Related topics.** [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md) · [Discrete Wavelet Transform](../notes/45_wavelet.md)

Further reading · [Ensemble EMD](https://pyemd.readthedocs.io/en/latest/eemd.html)

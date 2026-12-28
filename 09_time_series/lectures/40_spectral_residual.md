# 09.5f · Spectral Residual Anomaly Detection

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/40_spectral_residual.md) · [Lecture](../lectures/40_spectral_residual.md) · [Notebook](../notebooks/40_spectral_residual.ipynb)

**Syllabus coverage.** Spectral Residual (SR)

## 1. How can a short interruption stand out in a strongly repeating signal?

Repetition produces structure in the frequency spectrum. Remove the smooth local background of log amplitudes, retain phase and transform back to locate unusual activity in time.

![Spectral Residual Anomaly Detection · Input and Saliency](../diagrams/40_spectral_residual.svg)

A large local surprise can be separated from ordinary recurring peaks. Edge artifacts can look similar.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x$ | real window of length n |
| $F$ | n by n discrete Fourier matrix |
| $A,\phi$ | amplitude and phase vectors |
| $M$ | local averaging matrix over frequency bins |
| $\epsilon$ | positive numerical floor |
| $R,s$ | log residual and time saliency |

$$
F_{kt}=e^{-2\pi\mathrm i kt/n},\quad z=Fx,\quad A=|z|,\quad \phi=\arg z,\quad R=(I-M)\log(\max(A,\epsilon))\tag{1}
$$

Indices begin at zero and $\mathrm i^2=-1$. Subtracting a mean in log space divides each amplitude by a neighborhood geometric mean after exponentiation. Phase encodes location. Set the phase of exact zeros by convention.

$$
s=\left|\frac1n F^*\exp(R+\mathrm i\phi)\right|^2,\qquad d_t=\frac{s_t-\bar s_t}{\max(\bar s_t,\epsilon)}\tag{2}
$$

The star denotes conjugate transpose. Exponential, magnitude and square act entrywise. Here squared magnitude defines saliency and $\bar s_t$ is a local reference. Calibrate a cutoff on relative surprise d. A full transform uses the entire window. For online use score only the latest point, with any padding extrapolated from its past.

## 3. A worked example

Multiply **Background removal** by **Log amplitudes**. Predict the dimensions of **Log residual** and compute its top-left entry.

![Background removal times Log amplitudes gives Log residual](../diagrams/matrix/40_spectral_residual.svg)

$$
\begin{bmatrix}1/2&-1/2&0\\-1/3&2/3&-1/3\\0&-1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\4\\1\end{bmatrix}=\begin{bmatrix}-3/2\\2\\-3/2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (-1/2)(4) + (0)(1)=-3/2$. The central log amplitude exceeds its three-bin mean by two. Each edge uses a truncated two-bin neighborhood in this example.

### What if we multiply the entire series by ten?

Away from the floor, every log amplitude increases by the same constant. A row-normalized neighborhood average preserves constant vectors, so the subtraction cancels this increase.

$$
(I-M)(\log A+\log(10)\mathbf1)=(I-M)\log A\tag{4}
$$

A positive scale change also preserves phase. Hence the idealized saliency is unchanged. A change applied to only part of the window alters frequencies and need not cancel.

## 4. Why keep the phase?

Reindexing the DFT sum for $x'_{t}=x_{(t-r)\bmod n}$ gives $z'_k=e^{-2\pi \mathrm i kr/n}z_k$. Thus magnitudes and their smoothed log residuals stay fixed. With nonzero coefficients the reconstructed spectrum gains the same phase factors, shifting saliency by $r$. At an exact zero, assigning an arbitrary phase to a positive reconstructed magnitude can break this identity. To preserve it, keep such reconstructed coefficients zero. Discard phase and two spikes at different times become indistinguishable.

### What happens with a one-bin average?

The residual vanishes. All reconstructed magnitudes are one before inversion, leaving only phase information.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Frequency span | spectral background | residual collapses | ordinary peaks dominate |

**Strength.** A fast transform avoids fitting a labelled classifier.

**Assumptions and limitations.** Boundaries and abrupt normal regime changes can create false positives.

**Time and space.** FFT and inverse FFT cost $O(n\log n)$ time and $O(n)$ memory with efficient averaging.

## 6. Experiment

Compute a retrospective saliency map for a noisy cycle and an injected spike. Compare the map after circularly shifting the whole signal.

<details>
<summary>Worked solution</summary>

For this noisy example with nonzero Fourier coefficients, retaining phase makes saliency shift with the input.

</details>

## 7. Problem set

1. Why keep the phase?
2. What happens with a one-bin average?
3. Compute a retrospective saliency map for a noisy cycle and an injected spike. Compare the map after circularly shifting the whole signal.

[Open the problem set](../notebooks/40_spectral_residual.ipynb) · [Fourier Features and Harmonic Regression](../notes/46_fourier.md) · [MERLIN · Discord Discovery Across Lengths](../notes/41_merlin.md)

Further reading · [Spectral residual detection](https://arxiv.org/abs/1906.03821)

# 09.5f · Spectral Residual Anomaly Detection

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/40_spectral_residual.md) · [Lecture](../lectures/40_spectral_residual.md) · [Notebook](../notebooks/40_spectral_residual.ipynb)

### 1. The Big Picture (What & Why)

**How can a short interruption stand out in a strongly repeating signal?**

Repetition produces structure in the frequency spectrum. Remove the smooth local background of log amplitudes, retain phase and transform back to locate unusual activity in time.

### 2. How It Works (Intuition & Algorithm)

~~~text
Transform a finite signal
     |
     v
Subtract local mean log amplitude
     |
     v
Invert the residual spectrum and score peaks
~~~

### 3. Visual / Diagram

![Spectral Residual Anomaly Detection · Input and Saliency](../diagrams/40_spectral_residual.svg)

A large local surprise can be separated from ordinary recurring peaks. Edge artifacts can look similar.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Background removal** by **Log amplitudes**. Predict the dimensions of **Log residual** and compute its top-left entry.

![Background removal times Log amplitudes gives Log residual](../diagrams/matrix/40_spectral_residual.svg)

$$
\begin{bmatrix}1/2&-1/2&0\\-1/3&2/3&-1/3\\0&-1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\4\\1\end{bmatrix}=\begin{bmatrix}-3/2\\2\\-3/2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (-1/2)(4) + (0)(1)=-3/2$. The central log amplitude exceeds its three-bin mean by two. Each edge uses a truncated two-bin neighborhood in this example.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Frequency span | spectral background | residual collapses | ordinary peaks dominate |

**Strength.** A fast transform avoids fitting a labelled classifier.

**Assumptions and limitations.** Boundaries and abrupt normal regime changes can create false positives.

**Time and space.** FFT and inverse FFT cost $O(n\log n)$ time and $O(n)$ memory with efficient averaging.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute a retrospective saliency map for a noisy cycle and an injected spike. Compare the map after circularly shifting the whole signal.

**Sanity check.** For this noisy example with nonzero Fourier coefficients, retaining phase makes saliency shift with the input.

[Open the problem set](../notebooks/40_spectral_residual.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why keep the phase?**

<details>
<summary>Worked solution</summary>

Reindexing the DFT sum for $x'_{t}=x_{(t-r)\bmod n}$ gives $z'_k=e^{-2\pi \mathrm i kr/n}z_k$. Thus magnitudes and their smoothed log residuals stay fixed. With nonzero coefficients the reconstructed spectrum gains the same phase factors, shifting saliency by $r$. At an exact zero, assigning an arbitrary phase to a positive reconstructed magnitude can break this identity. To preserve it, keep such reconstructed coefficients zero. Discard phase and two spikes at different times become indistinguishable.

</details>

**Related topics.** [Fourier Features and Harmonic Regression](../notes/46_fourier.md) · [MERLIN · Discord Discovery Across Lengths](../notes/41_merlin.md)

Further reading · [Spectral residual detection](https://arxiv.org/abs/1906.03821)

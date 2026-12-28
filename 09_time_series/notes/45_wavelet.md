# 09.6d · Discrete Wavelet Transform

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/45_wavelet.md) · [Lecture](../lectures/45_wavelet.md) · [Notebook](../notebooks/45_wavelet.ipynb)

### 1. The Big Picture (What & Why)

**Where in time did a rapid fluctuation occur?**

A wavelet transform compares neighbors at several scales. Haar wavelets record one local average and one local contrast per pair. Repeating this on averages produces a coarse summary and details at different resolutions.

### 2. How It Works (Intuition & Algorithm)

~~~text
Filter adjacent samples
     |
     v
Keep one average and contrast per pair
     |
     v
Repeat on the averages or invert
~~~

### 3. Visual / Diagram

![Discrete Wavelet Transform · Approximation and Detail](../diagrams/45_wavelet.svg)

One pair changes internally while keeping the same sum. Its contrast reveals the event.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x$ | length n signal with even n |
| $a_k,d_k$ | approximation and detail at pair k |
| $H$ | two by two Haar matrix |
| $W$ | full orthonormal transform |
| $\lambda$ | nonnegative threshold |

$$
\begin{bmatrix}a_k\\d_k\end{bmatrix}=H\begin{bmatrix}x_{2k}\\x_{2k+1}\end{bmatrix},\quad H=\frac1{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix},\quad H^\top H=I\tag{1}
$$

Use zero-based indexing. Adding and subtracting the two outputs and dividing by $\sqrt2$ recovers the inputs. The factor makes each row unit length. Repeat on the approximation at dyadic lengths, keeping the detail coefficients. Every stage acts by orthonormal two-sample blocks on the selected pairs and leaves earlier details unchanged. The product is orthogonal since $(UV)^\top(UV)=V^\top U^\top UV=I$ for orthogonal factors. Hence $\|Wx\|^2=x^\top W^\top W x=\|x\|^2$.

$$
c=Wx,\qquad \|c\|_2^2=\|x\|_2^2,\qquad \hat x=W^\top\tilde c,\qquad \tilde d=\operatorname{sign}(d)\max(|d|-\lambda,0)\tag{2}
$$

For soft thresholding keep the coarsest averages unchanged and shrink details entrywise. This is the minimizer of squared coefficient error divided by two plus an L1 penalty on details. A forecast feature must respect the delay until all samples in its filter support are available.

#### Worked example

Multiply **Unscaled Haar** by **Adjacent pairs**. Predict the dimensions of **Sums and differences** and compute its top-left entry.

![Unscaled Haar times Adjacent pairs gives Sums and differences](../diagrams/matrix/45_wavelet.svg)

$$
\begin{bmatrix}1&1\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}3&2\\1&2\end{bmatrix}=\begin{bmatrix}4&4\\2&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3) + (1)(1)=4$. Divide the displayed product by $\sqrt2$ for the orthonormal coefficients. The second pair has equal readings and zero detail. For the first pair the transformed energy is $(16+4)/2=10$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Threshold | detail shrinkage | noise retained | sharp changes erased |

**Strength.** Localized coefficients describe transient events.

**Assumptions and limitations.** Decimation makes the coefficients sensitive to a one-sample shift. Padding changes edge details.

**Time and space.** The geometric sum of dyadic work gives $O(n)$ time and $O(n)$ coefficient storage for Haar analysis and synthesis.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute a one-level Haar transform. Reconstruct with and without the detail branch.

**Sanity check.** The complete reconstruction preserves energy and values. Dropping details gives the pair means.

[Open the problem set](../notebooks/45_wavelet.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can two consecutive samples be recovered from the approximation alone?**

<details>
<summary>Worked solution</summary>

The sum fixes only one constraint. The detail supplies the second independent equation.

</details>

**Related topics.** [Empirical Mode Decomposition and EEMD](../notes/44_emd.md) · [Fourier Features and Harmonic Regression](../notes/46_fourier.md)

Further reading · [Discrete wavelet transform](https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html)

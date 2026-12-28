# 09.6e · Fourier Features and Harmonic Regression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/46_fourier.md) · [Lecture](../lectures/46_fourier.md) · [Notebook](../notebooks/46_fourier.ipynb)

**Syllabus coverage.** Fourier Transform features

## 1. How can a regression model predict a cycle at dates it has never seen?

A point moving around a clock has two coordinates. Sine and cosine encode those coordinates for each seasonal frequency. Their weights learn both the size and timing of the cycle.

![Fourier Features and Harmonic Regression · Fundamental and Shifted cycle](../diagrams/46_fourier.svg)

A quarter-cycle shift changes the two coefficients while preserving amplitude.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $P$ | samples per period |
| $K$ | number of harmonics |
| $t$ | integer date from a fixed origin |
| $\omega_k$ | angular frequency |
| $X$ | n by (1 plus 2K) design matrix |
| $\beta$ | intercept and paired coefficients |
| $\lambda$ | ridge penalty |

$$
\omega_k=2\pi k/P,\quad X_{t,:}=[1,\cos(\omega_1t),\sin(\omega_1t),\ldots,\cos(\omega_Kt),\sin(\omega_Kt)],\quad \hat y=X\beta\tag{1}
$$

Expanding $A\cos(\omega t-\phi)$ gives cosine weight $a=A\cos\phi$ and sine weight $b=A\sin\phi$, so amplitude $A=\sqrt{a^2+b^2}$. The discrete Fourier transform $z_k=\sum_{t=0}^{n-1} y_t e^{-2\pi\mathrm i kt/n}$ measures these projections on the Fourier grid, with the negative imaginary part giving the sine projection.

$$
(X^\top X+\lambda D)\hat\beta=X^\top y,\quad D=\operatorname{diag}(0,1,\ldots,1),\qquad \hat y_{\rm future}=X_{\rm future}\hat\beta\tag{2}
$$

The gradient of $\|y-X\beta\|_2^2+\lambda\beta^\top D\beta$ is $2X^\top(X\beta-y)+2\lambda D\beta$ because $D$ is symmetric. Set it to zero. For $n$ samples covering full cycles from time zero, distinct nonzero Fourier-grid sine and cosine columns below Nyquist are orthogonal and have squared norm $n/2$, by summing the geometric series for each nonconstant complex exponential. Thus unpenalized paired coefficients are $2/n$ times the corresponding real and negative imaginary DFT projections. The zero in D leaves the intercept unpenalized. Use $K<P/2$ for complete pairs. For an even period the Nyquist cosine can enter alone. Discover frequencies on training data only and preserve the time origin across splits.

## 3. A worked example

Multiply **Quarter turns** by **Coefficients**. Predict the dimensions of **Cycle** and compute its top-left entry.

![Quarter turns times Coefficients gives Cycle](../diagrams/matrix/46_fourier.svg)

$$
\begin{bmatrix}1&1&0\\1&0&1\\1&-1&0\\1&0&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}5\\2\\1\end{bmatrix}=\begin{bmatrix}7\\6\\3\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(5) + (1)(2) + (0)(1)=7$. For period four the fitted levels are seven, six, three and four. The mean is five and the continuous sinusoid has amplitude $\sqrt5$.

### Why is a separate Nyquist sine redundant?

Set P to 12 and k to six. For integer dates, the angle is an integer multiple of pi.

$$
\sin(2\pi kt/P)=\sin(\pi t)=0,\qquad \cos(2\pi kt/P)=(-1)^t\tag{4}
$$

The sine column gives no information and makes the unregularized Gram matrix singular. A single alternating cosine captures this highest frequency.

## 4. Why keep both coordinates?

A single sine forces a zero crossing at the time origin. A cosine term frees the phase.

### If the original clock advances by a full period, what changes?

Each harmonic advances by an integer multiple of a full turn. Every design entry stays fixed.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Harmonics K | seasonal detail | misses sharp peaks | fits noisy wiggles |

**Strength.** Future calendar rows can be built in advance.

**Assumptions and limitations.** Fixed harmonics assume stable frequencies. Off-grid cycles can spread across bins.

**Time and space.** For p design columns a dense least-squares fit costs $O(np^2)$ when $n\ge p$ and $O(np)$ storage. Each forecast costs $O(p)$.

## 6. Experiment

Compare one and two harmonics for a known 24-step seasonal signal. Hold out the last two periods.

<details>
<summary>Worked solution</summary>

The second harmonic should reduce error because the generating clock includes it.

</details>

## 7. Problem set

1. Why keep both coordinates?
2. If the original clock advances by a full period, what changes?
3. Compare one and two harmonics for a known 24-step seasonal signal. Hold out the last two periods.

[Open the problem set](../notebooks/46_fourier.ipynb) · [TimesNet](../notes/24_timesnet.md) · [Spectral Residual Anomaly Detection](../notes/40_spectral_residual.md) · [Discrete Wavelet Transform](../notes/45_wavelet.md)

Further reading · [Dynamic harmonic regression](https://otexts.com/fpp3/dhr.html)

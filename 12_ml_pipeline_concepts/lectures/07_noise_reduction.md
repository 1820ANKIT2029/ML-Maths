# 12.4d · Noise Reduction

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_noise_reduction.md) · [Lecture](../lectures/07_noise_reduction.md) · [Notebook](../notebooks/07_noise_reduction.ipynb)

**Syllabus coverage.** Noise Reduction (8 methods: Smoothing, Binning, Regression, Wavelet, Savitzky-Golay, Gaussian, Median, Hampel)

## 1. How much noise can we remove without erasing a short event?

A sensor trace combines persistent signal, isolated spikes and small fluctuations. A smoother borrows strength across nearby samples. Every additional neighbor can also blur a real change.

![Noise Reduction · A three-point trailing average turns one spike into three smaller deviations. A median would remove this isolated spike.](../diagrams/07_noise_reduction.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y$ | n noisy readings |
| $S$ | smoothing matrix |
| $w$ | window length |
| $\sigma^2$ | independent noise variance |
| $X$ | local polynomial design |
| $e_1$ | first coordinate vector |

$$
\hat y=Sy,\quad S_{tj}=\mathbf1[t-w<j\le t]/\min(t,w),\qquad \operatorname{Cov}(\hat y)=\sigma^2SS^\top\tag{1}
$$

For full windows, equal weights divide noise variance by w. Normalize truncated boundary rows separately. A polynomial smoother instead fits local powers of time offset by least squares. At the target offset zero only the intercept remains.

$$
\hat y_t=e_1^\top(X^\top X)^{-1}X^\top y_{\rm window}\tag{2}
$$

Savitzky–Golay filtering uses these regression weights with full column rank. Centered filters require future readings. Use trailing windows or declare a reporting delay when deploying online.

## 3. A worked example

Multiply **Trailing mean** by **Readings**. Predict the shape of **Smoothed levels** and compute its top-left entry.

![Trailing mean times Readings gives Smoothed levels](../diagrams/matrix/07_noise_reduction.svg)

$$
\begin{bmatrix}1&0&0\\1/2&1/2&0\\1/3&1/3&1/3\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\2\\11\end{bmatrix}=\begin{bmatrix}2\\2\\5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(2) + (0)(11)=2$. Early rows renormalize the available observations. The third average is five. All entries above the diagonal vanish, so future readings have no effect.

### What is the lag on a linear ramp?

For $y_t=a+bt$ average the last w observations by summing their offsets.

$$
\hat y_t=y_t-b(w-1)/2\tag{4}
$$

With slope two and width five, the estimate trails the current signal by four units.

## 4. Does a smoother preserve constants?

A linear smoother preserves them exactly when every row sums to one.

### Can a median be represented by one fixed matrix?

No. The selected order statistic depends on input values and is generally nonlinear.

### Check the first rows and the lag

Take $y=f+\epsilon$ with fixed $f$ and $\operatorname{Cov}(\epsilon)=\sigma^2 I$. Then $\hat y-E[\hat y]=S\epsilon$, giving the covariance by taking the outer product and averaging. For time indices starting at one use $d_t=\min(t,w)$ available rows, each with weight $1/d_t$. Variance is $\sigma^2/d_t$. On a ramp, the average time offset is $-\sum_{k=0}^{d_t-1}k/d_t=-(d_t-1)/2$. This gives the stated lag for $t\ge w$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window width | smoothing strength | noisy estimates | lag and blurred peaks |

**Strength.** Can reduce measurement variance cheaply.

**Assumptions and limitations.** Temporal correlation changes the variance calculation. Smoothing targets changes the prediction task.

**Time and space.** A running mean costs $O(n)$ time and $O(w)$ buffer space.

| Method or check | How to use it |
|---|---|
| **Smoothing** | Average a trailing or centered neighborhood. |
| **Binning** | Replace local groups by summaries. |
| **Regression** | Fit a smooth conditional trend. |
| **Wavelet** | Threshold detail coefficients. |
| **Savitzky–Golay** | Use a local polynomial. |
| **Gaussian** | Weight neighbors by Gaussian distance. |
| **Median** | Suppress isolated impulses. |
| **Hampel** | Flag departures from a local median using local MAD. |

## 6. Experiment

Compare a rolling mean and median on an isolated spike. Change the last reading and test causality.

<details>
<summary>Worked solution</summary>

Every earlier filtered value must remain unchanged.

</details>

## 7. Problem set

1. Does a smoother preserve constants?
2. Can a median be represented by one fixed matrix?
3. Compare a rolling mean and median on an isolated spike. Change the last reading and test causality.

[Open the problem set](../notebooks/07_noise_reduction.ipynb) · [Outlier Detection and Treatment](../notes/06_outliers.md) · [Time-Aware Splits](../notes/27_time_splits.md)

Further reading · [Smoothing](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html) · [Time](https://otexts.com/fpp3/tscv.html)

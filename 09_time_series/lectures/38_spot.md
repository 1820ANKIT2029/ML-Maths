# 09.5d · Streaming Peaks Over Threshold · SPOT and DSPOT

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/38_spot.md) · [Lecture](../lectures/38_spot.md) · [Notebook](../notebooks/38_spot.ipynb)

**Syllabus coverage.** SPOT / DSPOT

## 1. How do we set a threshold beyond most of our observations?

Use a moderate threshold to collect enough extreme observations for fitting. A tail distribution then extrapolates a rarer alarm level. The drift-aware version (DSPOT) removes a moving local baseline before applying this idea.

![Streaming Peaks Over Threshold · SPOT and DSPOT · Reading and Extreme cutoff](../diagrams/38_spot.svg)

An observation above the initial threshold but below the alarm level can improve the tail estimate.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $u$ | initial threshold |
| $N,M$ | accepted observation count and count above u |
| $e$ | positive excess over u |
| $\xi,\sigma$ | tail shape and positive scale |
| $q$ | target upper-tail probability below M divided by N |
| $z_q$ | alarm level |

$$
P(X>u+e)\approx\frac MN(1+\xi e/\sigma)^{-1/\xi},\quad z_q=u+\frac{\sigma}{\xi}\left[\left(\frac{M}{Nq}\right)^\xi-1\right]\tag{1}
$$

Multiply the empirical chance of crossing u by the generalized Pareto survival conditional on crossing. For $\xi\ne0$ and $0<q<M/N$, raising $qN/M$ to the power $-\xi$ gives $1+\xi e/\sigma=(M/(Nq))^\xi>0$. Solving for $e$ and adding $u$ yields the alarm level. Fit shape and scale by maximizing the sum of excess log densities. At zero shape the negative log likelihood is $M\log\sigma+\sum_i e_i/\sigma$. Its derivative $(M\sigma-\sum_i e_i)/\sigma^2$ changes sign from negative to positive at the mean excess.

$$
z_q\big|_{\xi=0}=u+\sigma\log\frac{M}{Nq},\qquad r=(I-L)x,\quad L_{tj}=\frac{\mathbf1[t-w\le j<t]}w\tag{2}
$$

The strictly lower triangular matrix $L$ averages the previous $w$ rows after warmup. For DSPOT use the previous $w$ accepted readings when scoring a candidate. After skipping alarms these need not be consecutive raw readings. The notebook isolates a frozen cutoff with a moving average of all previous readings in the window. Apply the tail rule to residuals r and restore the local mean for raw alarms. Score first, exclude alarms from updates and refit on accepted excesses. A changing residual distribution can invalidate the nominal risk.

## 3. A worked example

Multiply **Residual operator** by **Readings**. Predict the dimensions of **Residuals** and compute its top-left entry.

![Residual operator times Readings gives Residuals](../diagrams/matrix/38_spot.svg)

$$
\begin{bmatrix}-1/2&-1/2&1&0\\0&-1/2&-1/2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\\5\\9\end{bmatrix}=\begin{bmatrix}2\\9/2\end{bmatrix}\tag{3}
$$

The first entry is $(-1/2)(2) + (-1/2)(4) + (1)(5) + (0)(9)=2$. Subtracting the previous two readings' mean gives two and 4.5. A centered smoother would use information unavailable at the alert time.

### Why does a logarithm appear for zero shape?

Write $a=M/(Nq)>1$ and use the exponential representation of a power. The numerator and denominator vanish together as the shape goes to zero.

$$
\lim_{\xi\to0}\frac{a^\xi-1}{\xi}=\lim_{\xi\to0}\frac{\exp(\xi\log a)-1}{\xi}=\log a\tag{4}
$$

For scale two and a ratio of ten, the limiting excess is $2\log(10)$, about 4.61. Ignoring the limit creates numerical cancellation near zero.

## 4. What if the estimated shape is negative?

The model has finite upper endpoint $u-\sigma/\xi$. A fitted endpoint below observed data signals an invalid fit.

### If M divided by N is 0.1 and q is 0.001, how far beyond u is the exponential alarm?

The gap is $\sigma\log(100)$, about 4.61 scale units. Decreasing q tenfold adds another 2.30 scale units.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Initial threshold | tail sample size | poor Pareto fit | unstable estimates |

**Strength.** Extrapolates rare alarm levels without labelled faults.

**Assumptions and limitations.** Dependent clusters violate simple tail sampling assumptions. Check stability across thresholds.

**Time and space.** A running mean costs $O(1)$ per reading with an $O(w)$ buffer. A likelihood pass over stored excesses costs $O(M)$.

## 6. Experiment

Fit a frozen exponential tail to a calibration sample. Compare raw and drift-adjusted cutoffs on a later rising baseline using past readings only.

<details>
<summary>Worked solution</summary>

The adjusted level follows the drift with delay. This isolates the baseline correction without online refitting.

</details>

## 7. Problem set

1. What if the estimated shape is negative?
2. If M divided by N is 0.1 and q is 0.001, how far beyond u is the exponential alarm?
3. Fit a frozen exponential tail to a calibration sample. Compare raw and drift-adjusted cutoffs on a later rising baseline using past readings only.

[Open the problem set](../notebooks/38_spot.ipynb) · [Statistical Process Control · CUSUM and EWMA](../notes/35_spc.md) · [Quantile Regression](../notes/28_quantile_regression.md)

Further reading · [SPOT and DSPOT](https://www.amossys.fr/wp-content/uploads/anomaly-detection-with-evt-1.pdf)

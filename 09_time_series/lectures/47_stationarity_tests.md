# 09.6f · Stationarity Tests · ADF, KPSS and Phillips–Perron

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/47_stationarity_tests.md) · [Lecture](../lectures/47_stationarity_tests.md) · [Notebook](../notebooks/47_stationarity_tests.ipynb)

**Syllabus coverage.** Stationarity tests (ADF, KPSS, PP)

## 1. Does a shock fade or permanently change the level?

A weakly stationary series has finite, stable first and second moments and covariance determined by lag. A random walk retains every innovation. The augmented Dickey–Fuller (ADF) and Phillips–Perron (PP) tests use a unit-root null. The Kwiatkowski–Phillips–Schmidt–Shin (KPSS) test starts from stationarity around specified deterministic terms.

![Stationarity Tests · ADF, KPSS and Phillips–Perron · Stationary AR and Unit root](../diagrams/47_stationarity_tests.svg)

An AR coefficient close to one can resemble a unit root in a short record.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y_t$ | level |
| $\Delta y_t$ | first difference |
| $d_t$ | deterministic terms such as intercept and trend |
| $p$ | ADF augmentation order |
| $\gamma$ | lagged level coefficient |
| $X$ | design with deterministic terms lagged level and difference lags |
| $n$ | effective sample size |

$$
\Delta y_t=d_t^\top a+\gamma y_{t-1}+\sum_{j=1}^p b_j\Delta y_{t-j}+e_t,\quad X^\top X\hat\theta=X^\top\Delta y,\quad \tau=\hat\gamma/\operatorname{se}(\hat\gamma)\tag{1}
$$

In an AR model with coefficients $\phi_i$ at lags $1,\ldots,p+1$, substitute $y_{t-i}=y_{t-1}-\sum_{j=1}^{i-1}\Delta y_{t-j}$ and subtract $y_{t-1}$. Collecting terms gives $\gamma=\sum_i\phi_i-1$ and $b_j=-\sum_{i=j+1}^{p+1}\phi_i$. Thus $\gamma=0$ corresponds to an AR polynomial root at one. Interpreting a negative coefficient as stationary requires the remaining root conditions. ADF estimates coefficients $\theta=(a,\gamma,b)$ by least squares with residuals e. Test zero against negative gamma using unit-root critical values. PP fits the unaugmented regression and corrects the statistic using short-run and long-run residual variance.

$$
\hat v=\hat c_0+2\sum_{j=1}^{\ell}(1-j/(\ell+1))\hat c_j,\quad S_t=\sum_{i=1}^t u_i,\quad \mathrm{KPSS}=\frac{\sum_{t=1}^n S_t^2}{n^2\hat v}\tag{2}
$$

ADF and PP use a unit-root null. KPSS takes stationarity around the chosen deterministic terms as its null. For KPSS, u contains residuals after regressing levels on deterministic terms. With autocovariances $\hat c_j=n^{-1}\sum_{t=j+1}^n u_tu_{t-j}$, bandwidth $\ell$ gives a Bartlett long-run variance estimate. Large sustained partial sums oppose stationarity. PP can use the same variance estimator on its own regression residuals. Neither failure to reject proves its null.

## 3. A worked example

Multiply **Cumulative sum** by **Demeaned residuals**. Predict the dimensions of **Partial sums** and compute its top-left entry.

![Cumulative sum times Demeaned residuals gives Partial sums](../diagrams/matrix/47_stationarity_tests.svg)

$$
\begin{bmatrix}1&0&0\\1&1&0\\1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\-2\end{bmatrix}=\begin{bmatrix}1\\2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(1) + (0)(-2)=1$. The partial sums are one, two and zero. Their squared sum is five. At bandwidth zero the long-run variance estimate is $(1^2+1^2+(-2)^2)/3=2$, giving illustrative KPSS statistic $5/18$. Three points cannot support meaningful asymptotic inference.

### Why can a very persistent stationary process confuse a test?

For an AR(1) with coefficient between zero and one, the remaining fraction of a shock after h periods is $\rho^h$. Solve for the half-life.

$$
h_{1/2}=\frac{\log(1/2)}{\log\rho},\qquad h_{1/2}(0.99)\approx69\tag{4}
$$

A 40-observation record spans less than one half-life. A unit-root test may have little power against this stationary alternative. Longer observations and compatible deterministic terms help interpret the result.

## 4. What if ADF rejects and KPSS does not?

With compatible deterministic terms this supports the chosen stationary specification. Check residuals and rolling stability before selecting a model.

### What if both reject?

A break or nonlinear trend may fit neither simple null. Inspect the dates and repeat the analysis with a justified specification.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| ADF lag order | short-run correction | correlated errors | low power |

**Strength.** Complementary nulls help diagnose uncertainty.

**Assumptions and limitations.** Breaks, near-unit roots and omitted trends distort interpretation. Decide the specification before examining p-values.

**Time and space.** For fixed p dense ADF costs $O(n(p+2)^2)$ and $O(n(p+2))$ storage with an intercept. Direct variance estimation costs $O(n\ell)$.

## 6. Experiment

Apply ADF and KPSS with intercepts to white noise, its cumulative sum and the differenced walk. Inspect statistics and reported p-value bounds.

<details>
<summary>Worked solution</summary>

The differenced walk recovers the innovations except the first. A sample can yield ambiguous tests. KPSS warnings about tabulated limits give bounds.

</details>

## 7. Problem set

1. What if ADF rejects and KPSS does not?
2. What if both reject?
3. Apply ADF and KPSS with intercepts to white noise, its cumulative sum and the differenced walk. Inspect statistics and reported p-value bounds.

[Open the problem set](../notebooks/47_stationarity_tests.ipynb) · [ARIMA](../notes/01_arima.md) · [Deseasonalisation and Differencing](../notes/48_differencing.md) · [Change Points · PELT, BOCPD and ruptures](../notes/49_change_points.md)

Further reading · [ADF and KPSS tests](https://www.statsmodels.org/stable/examples/notebooks/generated/stationarity_detrending_adf_kpss.html) · [Phillips–Perron test](https://arch.readthedocs.io/en/latest/unitroot/generated/arch.unitroot.PhillipsPerron.html) · [Stationarity and differencing](https://otexts.com/fpp3/stationarity.html)

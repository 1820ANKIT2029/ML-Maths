# 09.4g · Conformal Prediction Intervals

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/34_conformal.md) · [Lecture](../lectures/34_conformal.md) · [Notebook](../notebooks/34_conformal.ipynb)

### 1. The Big Picture (What & Why)

**Can a point forecast be turned into a prediction interval without assuming Gaussian errors?**

Split conformal prediction uses held-out residual ranks to choose a radius. Time series require special care because nearby observations and changing regimes can invalidate the usual exchangeability argument.

### 2. How It Works (Intuition & Algorithm)

~~~text
Freeze a point predictor
     |
     v
Collect errors on a later calibration block
     |
     v
Choose the rank before scoring the test block
~~~

### 3. Visual / Diagram

![Conformal Prediction Intervals · Upper endpoint and Lower endpoint](../diagrams/34_conformal.svg)

A radius of two produces constant width four even if local volatility changes.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $y,\hat y$ | n calibration targets and predictions |
| $s$ | absolute error column |
| $\alpha$ | miscoverage target |
| $k$ | one-based rank |
| $q$ | calibrated radius |
| $f$ | frozen test predictions |

$$
s=|y-\hat y|,\quad k=\lceil(n+1)(1-\alpha)\rceil,\quad q=s_{(k)}\tag{1}
$$

With exchangeable scores and no ties, the next score has a uniform rank among $n+1$ scores. For $k\le n$, $|y_{\rm new}-f|\le q$ holds exactly when the new rank is at most $k$ in the absence of ties. Thus coverage equals $k/(n+1)\ge1-\alpha$. With random tie-breaking the rank is still uniform and every rank through $k$ qualifies, so inclusive endpoints can increase coverage. Use an infinite radius if $k=n+1$.

$$
[\mathrm{lower},\mathrm{upper}]=[f,f]+q\mathbf1[-1,1]\tag{2}
$$

This is a marginal guarantee under the rank assumptions. A chronological split prevents training leakage but does not establish exchangeability. For dependent streams monitor coverage, width and run lengths of misses. Recalibrate only with labels already observed, separately by horizon.

#### Worked example

Multiply **Endpoint signs and means** by **Forecast and radius**. Predict the dimensions of **Endpoints** and compute its top-left entry.

![Endpoint signs and means times Forecast and radius gives Endpoints](../diagrams/matrix/34_conformal.svg)

$$
\begin{bmatrix}1&-1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}8\\2\end{bmatrix}=\begin{bmatrix}6\\10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(8) + (-1)(2)=6$. A prediction of eight yields the interval from six to ten. Both endpoints count as covered.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Calibration length | rank precision and recency | coarse or infinite intervals | obsolete error distribution |

**Strength.** Wraps an arbitrary point predictor.

**Assumptions and limitations.** Coverage for one horizon does not imply joint path coverage. Measure by regime.

**Time and space.** Sorting n errors takes $O(n\log n)$ work and $O(n)$ memory. A fixed interval takes constant time.

### 6. Practical Checks & Companion Notebook

**Experiment.** Calibrate once on earlier noise, increase the test variance halfway through and measure coverage across blocks.

**Sanity check.** A fixed radius can undercover after the shift. Avoid using test errors to choose the initial radius.

[Open the problem set](../notebooks/34_conformal.ipynb)

### 7. Interview / Exam One-Liners & Connections

**What minimum n permits a finite 95 percent split radius?**

<details>
<summary>Worked solution</summary>

Require $(n+1)0.95\le n$. This gives $n\ge19$. At 19 the radius is the largest calibration score.

</details>

**Related topics.** [Conformalized Quantile Regression](../notes/29_cqr.md) · [Quantile Regression](../notes/28_quantile_regression.md)

Further reading · [Conformal prediction for time series](https://arxiv.org/abs/2107.07511) · [Adaptive conformal inference](https://arxiv.org/abs/2106.00170)

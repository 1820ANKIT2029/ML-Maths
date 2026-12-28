# 09.1k · Granger Causality

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/11_granger.md) · [Lecture](../lectures/11_granger.md) · [Notebook](../notebooks/11_granger.ipynb)

### 1. The Big Picture (What & Why)

**Do yesterday's orders help predict shipments beyond the shipment history itself?**

Granger testing compares nested predictive models. The label refers to incremental forecasting information conditional on the chosen history. A shared unobserved driver can explain a positive result.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose aligned stationary series and lags
     |
     v
Fit restricted and unrestricted models on matching dates
     |
     v
Test the extra coefficients jointly
~~~

### 3. Visual / Diagram

![Granger Causality · Orders and Shipments](../diagrams/11_granger.svg)

Orders lead shipments by one in this illustration. A lead alone does not identify a physical cause.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $y$ | n aligned response rows |
| $X$ | own history and controls |
| $Z$ | r candidate lag columns |
| $a,b$ | regression coefficients |
| $RSS_R,RSS_U$ | restricted and full residual sums |
| $k$ | full parameter count |

$$
y=Xa+Zb+e,\qquad H_0:b=0\tag{1}
$$

Fit both models on identical rows. Under the null, adding $r$ predictors removes some residual variation by chance. Compare the improvement per restriction with the unrestricted residual variance per remaining degree of freedom.

$$
F=\frac{(RSS_R-RSS_U)/r}{RSS_U/(n-k)}\tag{2}
$$

For full-rank nested designs with $n>k$ and positive unrestricted residual sum, let $P_R,P_U$ project onto the two column spaces. Nesting gives $P_UP_R=P_R=P_RP_U$, so $P_U-P_R$ and $I-P_U$ are orthogonal projectors of ranks $r$ and $n-k$. The two sums of squares in the ratio are $\|(P_U-P_R)y\|^2$ and $\|(I-P_U)y\|^2$. Under the null with fixed designs and spherical Gaussian errors, division by the noise variance yields independent chi-squares of those ranks, giving the exact F law. Dynamic regressions generally rely on asymptotic inference with appropriate regularity conditions. Check lag order, stationarity and residual dependence. Integrated or cointegrated systems need a suitable alternative specification.

#### Worked example

Multiply **Own and extra lags** by **Coefficients**. Predict the dimensions of **Full prediction** and compute its top-left entry.

![Own and extra lags times Coefficients gives Full prediction](../diagrams/matrix/11_granger.svg)

$$
\begin{bmatrix}1&2\\2&0\\1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1\end{bmatrix}=\begin{bmatrix}5/2\\1\\7/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (2)(1)=5/2$. Removing the second column while holding coefficients fixed deletes contributions 2, 0 and 3. The actual restricted fit must reestimate the remaining coefficients.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Lag count | delays tested | effect omitted | power lost |

**Strength.** Makes incremental information testable.

**Assumptions and limitations.** Multiple lag searches inflate false positives. Do not infer intervention effects from a rejection.

**Time and space.** Two dense least-squares fits cost $O(nk^2+k^3)$ time and $O(nk)$ storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Generate a lagged predictive association and compare nested training errors and chronological test errors.

**Sanity check.** Check identical row alignment. Training RSS cannot increase, and the two fits can tie. Test improvement is empirical.

[Open the problem set](../notebooks/11_granger.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why can RSS never increase in the full least-squares fit?**

<details>
<summary>Worked solution</summary>

The full coefficient set includes $b=0$. It can reproduce the restricted optimum exactly.

</details>

**Related topics.** [Vector Autoregression](../notes/04_var.md) · [Stationarity Tests · ADF, KPSS and Phillips–Perron](../notes/47_stationarity_tests.md)

Further reading · [Granger non-causality tests](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.grangercausalitytests.html) · [Vector autoregressions](https://www.statsmodels.org/stable/vector_ar.html)

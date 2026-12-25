# 09.1b · Seasonal ARIMA

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/02_sarima.md) · [Lecture](../lectures/02_sarima.md) · [Notebook](../notebooks/02_sarima.ipynb)

### 1. The Big Picture (What & Why)

**How can yesterday and the same day last week both inform a prediction?**

SARIMA extends ARIMA with lags and differences measured in full cycles. A store can show both short-lived demand shocks and a stable weekend pattern.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose the seasonal period from the calendar
     |
     v
Difference at seasonal and ordinary lags as needed
     |
     v
Fit both lag structures and reconstruct levels
~~~

### 3. Visual / Diagram

![Seasonal ARIMA · Observed and Previous year](../diagrams/02_sarima.svg)

Each quarter exceeds its year-earlier value by two even though successive quarters swing sharply.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $s$ | period in samples |
| $B$ | one-step lag |
| $d,D$ | ordinary and seasonal difference counts |
| $w_t$ | transformed series |
| $\phi,\Phi$ | ordinary and seasonal AR polynomials |
| $\theta,\Theta$ | corresponding MA polynomials |
| $\epsilon_t$ | innovations |

$$
w_t=(1-B)^d(1-B^s)^D y_t,\qquad \phi(B)\Phi(B^s)w_t=\theta(B)\Theta(B^s)\epsilon_t\tag{1}
$$

Orders $(p,d,q)(P,D,Q)_s$ specify the degrees of these four polynomials and the two differences. For unit AR orders and coefficients $a,b$, multiply $(1-aB)(1-bB^s)$. Moving the noncurrent terms to the right creates an interaction at lag $s+1$.

$$
w_t=a w_{t-1}+b w_{t-s}-ab w_{t-s-1}+\epsilon_t\tag{2}
$$

This special case omits MA and intercept terms. The interaction coefficient is constrained by the other two. Estimate by likelihood and inspect residual correlations at multiples of the period.

#### Worked example

Multiply **Seasonal contrasts** by **Two cycles**. Predict the dimensions of **Changes** and compute its top-left entry.

![Seasonal contrasts times Two cycles gives Changes](../diagrams/matrix/02_sarima.svg)

$$
\begin{bmatrix}-1&0&1&0\\0&-1&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}5\\9\\7\\11\end{bmatrix}=\begin{bmatrix}2\\2\end{bmatrix}\tag{3}
$$

The first entry is $(-1)(5) + (0)(9) + (1)(7) + (0)(11)=2$. At period two each phase rose by two. The rows subtract the corresponding previous phase, skipping the intervening observation.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Seasonal order D | seasonal differencing | cycle remains | negative seasonal correlation |

**Strength.** Handles repeated patterns with few coefficients.

**Assumptions and limitations.** A fixed period needs a regular calendar. Compare to seasonal naive on complete held-out cycles.

**Time and space.** For fixed orders one residual pass is linear in n with a lag buffer reaching the longest seasonal interaction.

### 6. Practical Checks & Companion Notebook

**Experiment.** Estimate a seasonal drift using completed cycles and compare it with copying the last cycle.

**Sanity check.** Constant year-over-year growth should favor the drift adjustment. No target-cycle values enter the fit.

[Open the problem set](../notebooks/02_sarima.ipynb)

### 7. Interview / Exam One-Liners & Connections

**When is seasonal naive exact in expectation?**

<details>
<summary>Worked solution</summary>

If $y_t=y_{t-s}+\epsilon_t$ with conditionally centered innovations, the best next-cycle mean copies the latest observed cycle.

</details>

**Related topics.** [ARIMA](../notes/01_arima.md) · [SARIMAX](../notes/03_sarimax.md) · [Deseasonalisation and Differencing](../notes/48_differencing.md)

Further reading · [Seasonal ARIMA](https://otexts.com/fpp3/seasonal-arima.html)

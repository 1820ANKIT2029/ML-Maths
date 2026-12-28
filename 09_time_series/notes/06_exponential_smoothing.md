# 09.1f · SES, Holt and Holt–Winters

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/06_exponential_smoothing.md) · [Lecture](../lectures/06_exponential_smoothing.md) · [Notebook](../notebooks/06_exponential_smoothing.ipynb)

### 1. The Big Picture (What & Why)

**How quickly should a forecast respond to a sudden change?**

Exponential smoothing updates a running estimate using a fraction of the latest surprise. Simple exponential smoothing (SES) tracks a level. Holt adds a slope and Holt–Winters adds a seasonal pattern.

### 2. How It Works (Intuition & Algorithm)

~~~text
Predict using the previous state
     |
     v
Correct level, trend and season with the new observation
     |
     v
Project the updated state forward
~~~

### 3. Visual / Diagram

![SES, Holt and Holt–Winters · Observations and SES with gain 0.5](../diagrams/06_exponential_smoothing.svg)

The fitted level moves halfway toward each new value. Use the previous level for a one-step forecast.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $y_t$ | measurement |
| $\ell_t,b_t$ | level and slope |
| $s_t$ | additive seasonal effect of period m |
| $\alpha,\beta,\gamma$ | smoothing weights |
| $h$ | positive horizon |

$$
\ell_t=\alpha(y_t-s_{t-m})+(1-\alpha)(\ell_{t-1}+b_{t-1}),\quad b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1}\tag{1}
$$

Remove the previous seasonal effect before updating the level. Smooth the change in level to update the slope. One additive Holt–Winters convention estimates seasonality from the residual against the prior level and trend.

$$
s_t=\gamma(y_t-\ell_{t-1}-b_{t-1})+(1-\gamma)s_{t-m},\quad \hat y_{t+h|t}=\ell_t+hb_t+s_{t+h-m\lceil h/m\rceil}\tag{2}
$$

The seasonal index $t+h-m\lceil h/m\rceil$ differs from the forecast date by whole cycles and lies between $t-m+1$ and $t$. This selects the most recent observed phase even when $h$ spans several cycles. Remove seasonal terms for Holt. Set the slope to zero for SES, giving $\ell_t=(1-\alpha)\ell_{t-1}+\alpha y_t$. Estimate initial states and gains from training errors. Use multiplicative seasonality only where ratios are meaningful.

#### Worked example

Multiply **SES weights** by **Initial and two readings**. Predict the dimensions of **Final level** and compute its top-left entry.

![SES weights times Initial and two readings gives Final level](../diagrams/matrix/06_exponential_smoothing.svg)

$$
\begin{bmatrix}1/4&1/4&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\8\\10\end{bmatrix}=\begin{bmatrix}8\end{bmatrix}\tag{3}
$$

The first entry is $(1/4)(4) + (1/4)(8) + (1/2)(10)=8$. At half gain the first update gives six and the next eight. The weights reveal how quickly old information disappears.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Level gain | reaction speed | slow adaptation | follows noise |

**Strength.** Fast updates need little history.

**Assumptions and limitations.** A permanent straight-line trend may extrapolate poorly. Validate damping and seasonal period.

**Time and space.** Each pass costs $O(n)$ with $O(m)$ seasonal storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare fitted and one-step errors for several gains on a level shift.

**Sanity check.** At gain one the fitted error vanishes. The forecast error at the change remains four.

[Open the problem set](../notebooks/06_exponential_smoothing.ipynb)

### 7. Interview / Exam One-Liners & Connections

**What is the weight of an observation k steps old in SES?**

<details>
<summary>Worked solution</summary>

Repeated substitution gives $\alpha(1-\alpha)^k$. The remaining initial-state mass after t updates is $(1-\alpha)^t$.

</details>

**Related topics.** [ETS Models](../notes/07_ets.md) · [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md)

Further reading · [Exponential smoothing and state space models](https://otexts.com/fpp3/expsmooth.html) · [Holt–Winters seasonal methods](https://otexts.com/fpp3/holt-winters.html)

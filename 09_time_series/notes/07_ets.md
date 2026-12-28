# 09.1g · ETS Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/07_ets.md) · [Lecture](../lectures/07_ets.md) · [Notebook](../notebooks/07_ets.ipynb)

### 1. The Big Picture (What & Why)

**How can two models agree on a forecast but disagree on uncertainty?**

ETS specifies an error law, trend and seasonal form. The same point recurrence used for smoothing can be embedded in a probability model to forecast an entire distribution.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose error, trend and seasonal components
     |
     v
Fit states and variance by likelihood
     |
     v
Propagate future innovations
~~~

### 3. Visual / Diagram

![ETS Models · Mean plus one SD and Mean minus one SD](../diagrams/07_ets.svg)

The mean stays at ten while future level shocks accumulate. The curves use gain one half and unit innovation variance.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $y_t$ | observation |
| $\ell_t$ | latent level |
| $\epsilon_t$ | independent centered innovation |
| $\sigma^2$ | innovation variance |
| $\alpha$ | level gain |
| $h$ | horizon |

$$
y_t=\ell_{t-1}+\epsilon_t,\qquad \ell_t=\ell_{t-1}+\alpha\epsilon_t\tag{1}
$$

ETS(A,N,N) uses additive error and no trend or seasonality. Gaussian fitting minimizes $n\log\sigma^2/2+\sum_t\epsilon_t^2/(2\sigma^2)$ up to a constant. Summing the state increments gives $\ell_{T+h-1}=\ell_T+\alpha\sum_{j=1}^{h-1}\epsilon_{T+j}$. Substitute this into the observation equation at $T+h$.

$$
y_{T+h}-\ell_T=\epsilon_{T+h}+\alpha\sum_{j=1}^{h-1}\epsilon_{T+j},\quad \operatorname{Var}_T(y_{T+h})=\sigma^2[1+(h-1)\alpha^2]\tag{2}
$$

Independent innovations remove cross terms. With multiplicative errors the innovation size scales with the fitted mean. Additive trend or seasonality requires extra states. Compare supported models by information criteria and rolling errors.

#### Worked example

Multiply **Shock loading** by **Future shocks**. Predict the dimensions of **Path errors** and compute its top-left entry.

![Shock loading times Future shocks gives Path errors](../diagrams/matrix/07_ets.svg)

$$
\begin{bmatrix}1&0&0\\1/2&1&0\\1/2&1/2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\\1\end{bmatrix}=\begin{bmatrix}2\\0\\3/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1) + (0)(1)=2$. The second forecast error is zero because half of the first shock cancels the second. The same first shock appears in all later errors.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Level gain | shock persistence | sluggish tracking | fast variance growth |

**Strength.** Generates coherent future paths.

**Assumptions and limitations.** Conditional formulas treat fitted parameters and the current state as known.

**Time and space.** A fixed seasonal specification takes $O(n)$ per likelihood pass and $O(m)$ state space for period m.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate future errors from an innovation loading matrix and compare empirical variance with theory.

**Sanity check.** At zero-based row j the expected variance is one plus 0.25 times j.

[Open the problem set](../notebooks/07_ets.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Are forecast errors at two horizons independent?**

<details>
<summary>Worked solution</summary>

At horizons one and two the shared shock produces covariance $\alpha\sigma^2$. A nonzero covariance rules out independence. With $\alpha=0$ the errors are independent innovations. Independent marginal draws would erase it.

</details>

**Related topics.** [SES, Holt and Holt–Winters](../notes/06_exponential_smoothing.md) · [State Space Models and Kalman Inference](../notes/09_kalman.md)

Further reading · [Exponential smoothing and state space models](https://otexts.com/fpp3/expsmooth.html)

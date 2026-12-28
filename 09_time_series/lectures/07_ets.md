# 09.1g · ETS Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/07_ets.md) · [Lecture](../lectures/07_ets.md) · [Notebook](../notebooks/07_ets.ipynb)

**Syllabus coverage.** ETS Models

## 1. How can two models agree on a forecast but disagree on uncertainty?

ETS specifies an error law, trend and seasonal form. The same point recurrence used for smoothing can be embedded in a probability model to forecast an entire distribution.

![ETS Models · Mean plus one SD and Mean minus one SD](../diagrams/07_ets.svg)

The mean stays at ten while future level shocks accumulate. The curves use gain one half and unit innovation variance.

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Shock loading** by **Future shocks**. Predict the dimensions of **Path errors** and compute its top-left entry.

![Shock loading times Future shocks gives Path errors](../diagrams/matrix/07_ets.svg)

$$
\begin{bmatrix}1&0&0\\1/2&1&0\\1/2&1/2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\\1\end{bmatrix}=\begin{bmatrix}2\\0\\3/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1) + (0)(1)=2$. The second forecast error is zero because half of the first shock cancels the second. The same first shock appears in all later errors.

### Why are future ETS errors correlated?

At horizon one the error is the first innovation. At horizon two the innovation from step one has already changed the level by $\alpha\epsilon_{T+1}$. Stack these two errors.

$$
\operatorname{Cov}_T\begin{pmatrix}e_1\\e_2\end{pmatrix}=\sigma^2\begin{bmatrix}1&\alpha\\\alpha&1+\alpha^2\end{bmatrix}\tag{4}
$$

With $\alpha=0.5$ and unit variance, the error variance of two-period total demand is $1+1.25+2(0.5)=3.25$. Independent draws from the two marginals would underestimate this risk.

## 4. Are forecast errors at two horizons independent?

At horizons one and two the shared shock produces covariance $\alpha\sigma^2$. A nonzero covariance rules out independence. With $\alpha=0$ the errors are independent innovations. Independent marginal draws would erase it.

### What is the three-step variance?

The last loading row has squared length $0.25+0.25+1=1.5$. Multiply by the innovation variance to obtain $1.5\sigma^2$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Level gain | shock persistence | sluggish tracking | fast variance growth |

**Strength.** Generates coherent future paths.

**Assumptions and limitations.** Conditional formulas treat fitted parameters and the current state as known.

**Time and space.** A fixed seasonal specification takes $O(n)$ per likelihood pass and $O(m)$ state space for period m.

## 6. Experiment

Simulate future errors from an innovation loading matrix and compare empirical variance with theory.

<details>
<summary>Worked solution</summary>

At zero-based row j the expected variance is one plus 0.25 times j.

</details>

## 7. Problem set

1. Are forecast errors at two horizons independent?
2. What is the three-step variance?
3. Simulate future errors from an innovation loading matrix and compare empirical variance with theory.

[Open the problem set](../notebooks/07_ets.ipynb) · [SES, Holt and Holt–Winters](../notes/06_exponential_smoothing.md) · [State Space Models and Kalman Inference](../notes/09_kalman.md)

Further reading · [Exponential smoothing and state space models](https://otexts.com/fpp3/expsmooth.html)

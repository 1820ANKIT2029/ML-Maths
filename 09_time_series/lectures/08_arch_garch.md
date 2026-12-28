# 09.1h · ARCH and GARCH

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/08_arch_garch.md) · [Lecture](../lectures/08_arch_garch.md) · [Notebook](../notebooks/08_arch_garch.ipynb)

**Syllabus coverage.** ARCH / GARCH

## 1. Why do large surprises often arrive in clusters?

Autoregressive conditional heteroskedasticity (ARCH) and its generalized version (GARCH) forecast the size of the next error even when its direction is unpredictable. ARCH reacts to past squared shocks. GARCH also remembers previous variance estimates.

![ARCH and GARCH · Squared shock and Variance before shock](../diagrams/08_arch_garch.svg)

The large shock at step three affects variance starting at step four. Parameters are 0.1, 0.2 and 0.7.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $e_t$ | mean residual |
| $z_t$ | standardized independent shock with unit variance and zero mean |
| $h_t$ | conditional variance |
| $\omega$ | positive intercept |
| $\alpha,\beta$ | nonnegative shock and variance coefficients |

$$
e_t=\sqrt{h_t}z_t,\qquad h_t=\omega+\alpha e_{t-1}^2+\beta h_{t-1}\tag{1}
$$

ARCH(1) sets $\beta=0$. For GARCH(1,1) fit a Gaussian conditional objective $\tfrac12\sum_t(\log h_t+e_t^2/h_t)$. Since $E[e_t^2]=E[h_t]$, a constant finite mean variance solves $\bar h=\omega+(\alpha+\beta)\bar h$.

$$
\bar h=\frac{\omega}{1-\alpha-\beta},\quad E_T[h_{T+k}]=\bar h+(\alpha+\beta)^{k-1}(h_{T+1}-\bar h)\tag{2}
$$

For finite variance use $\alpha+\beta<1$. Since $h_t$ is known one step earlier and $E_{t-1}[z_t^2]=1$, $E_{t-1}[e_t^2]=h_t$. Thus $v_k=E_T[h_{T+k}]$ satisfies $v_1=h_{T+1}$ and $v_{k+1}-\bar h=(\alpha+\beta)(v_k-\bar h)$ by iterated expectation. Iterating gives the exponent $k-1$. Forecast standard deviation by taking the square root of the forecast variance, distinguishing this from expected standard deviation.

## 3. A worked example

Multiply **Variance weights** by **Constant shock and variance**. Predict the dimensions of **Next variance** and compute its top-left entry.

![Variance weights times Constant shock and variance gives Next variance](../diagrams/matrix/08_arch_garch.svg)

$$
\begin{bmatrix}1/10&1/5&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\6\\1\end{bmatrix}=\begin{bmatrix}2\end{bmatrix}\tag{3}
$$

The first entry is $(1/10)(1) + (1/5)(6) + (7/10)(1)=2$. A squared shock of six doubles the next variance to two. Changing the sign of the original residual has no effect.

### How would we estimate volatility parameters?

Condition on past observations and assume Gaussian standardized shocks. Substitute the recursively computed positive variance into each Gaussian log density and drop constants.

$$
-\log L=\tfrac12\sum_t(\log h_t+e_t^2/h_t)+\mathrm{constant}\tag{4}
$$

For a residual of two, a variance of one contributes two and a variance of four contributes about 1.19 before constants. The log term prevents reducing the loss indefinitely by inflating every variance.

## 4. Why can raw residual autocorrelation be zero?

For $j>0$, $E[e_t e_{t-j}]=E[e_{t-j}\sqrt{h_t}E_{t-1}(z_t)]=0$. The standardized shock has constant conditional second moment one. The residual has conditional second moment $h_t$, which can vary.

### How long does excess variance take to halve?

At persistence 0.9 solve $0.9^k=0.5$. The solution is about 6.58 additional periods, so seven integer steps drop it below half.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Persistence | variance memory | clusters fade too fast | near nonstationarity |

**Strength.** Tracks changing forecast scale.

**Assumptions and limitations.** Symmetric squared shocks miss sign effects. Inspect squared standardized residuals for remaining structure.

**Time and space.** Each likelihood evaluation costs $O(n)$ time with constant recursion memory.

## 6. Experiment

Apply a single shock and compare mean reversion for three persistence values with a common long-run variance.

<details>
<summary>Worked solution</summary>

All curves start at the same next variance. Higher persistence slows decay.

</details>

## 7. Problem set

1. Why can raw residual autocorrelation be zero?
2. How long does excess variance take to halve?
3. Apply a single shock and compare mean reversion for three persistence values with a common long-run variance.

[Open the problem set](../notebooks/08_arch_garch.ipynb) · [ETS Models](../notes/07_ets.md) · [DeepAR](../notes/30_deepar.md)

Further reading · [Univariate volatility models](https://arch.readthedocs.io/en/latest/univariate/univariate_volatility_modeling.html)

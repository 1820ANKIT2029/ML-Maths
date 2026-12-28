# 09.6g · Deseasonalisation and Differencing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/48_differencing.md) · [Lecture](../lectures/48_differencing.md) · [Notebook](../notebooks/48_differencing.ipynb)

**Syllabus coverage.** Deseasonalisation & Differencing

## 1. How do we return a forecast of changes to the units a decision maker needs?

Seasonal adjustment subtracts a repeating estimate. Seasonal differencing compares a value to the same phase one cycle ago. The inverse depends on which operation produced the model target.

![Deseasonalisation and Differencing · Anchor from previous cycle and Integrated forecast](../diagrams/48_differencing.svg)

With period two and predicted seasonal changes of one, each phase gains one per cycle.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $B$ | backshift taking a value to its predecessor |
| $s$ | seasonal period |
| $a_t$ | estimated additive seasonal effect |
| $z_t$ | adjusted series |
| $w_t$ | seasonal difference |
| $T$ | last observed time |
| $H$ | forecast horizon length |

$$
z_t=y_t-a_t,\quad w_t=(1-B^s)y_t=y_t-y_{t-s},\qquad (1-B)(1-B^s)y_t=y_t-y_{t-1}-y_{t-s}+y_{t-s-1}\tag{1}
$$

A fixed periodic effect cancels when the same phase is subtracted. Adjustment preserves the underlying level. Differencing removes the reference level too. To invert seasonal differences add the observation s steps earlier, using a previous forecast after the first cycle.

$$
\hat y=b+L_s\hat y+\hat w,\quad (L_s)_{ij}=\mathbf1[i=j+s],\qquad \hat y=(I-L_s)^{-1}(b+\hat w)\tag{2}
$$

The horizon vectors have length H. Entry $b_i=y_{T+i-s}$ for $i\le s$ and zero thereafter. Each power $L_s^j$ shifts by $js$ rows. For $m=\lceil H/s\rceil$ the power $L_s^m$ vanishes. Thus $(I-L_s)\sum_{j=0}^{m-1}L_s^j=I$, proving invertibility and explaining the repeated accumulation of changes. For ordinary differences set s to one. Invert combined differences in reverse order. For adjusted data simply add the future seasonal estimate. Invert simulated paths separately to retain forecast dependence.

## 3. A worked example

Multiply **Integration** by **Changes**. Predict the dimensions of **Cumulative changes** and compute its top-left entry.

![Integration times Changes gives Cumulative changes](../diagrams/matrix/48_differencing.svg)

$$
\begin{bmatrix}1&0&0\\1&1&0\\1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\\3\end{bmatrix}=\begin{bmatrix}2\\1\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1) + (0)(3)=2$. With last observed level ten, adding the anchor to cumulative changes two, one and four gives forecasts 12, 11 and 14.

### What is a warning sign of overdifferencing?

Let the original observations be independent with common variance v. Two successive differences share exactly one term with opposite signs.

$$
\operatorname{Cov}(y_t-y_{t-1},y_{t-1}-y_{t-2})=-v,\qquad \operatorname{Var}(\Delta y_t)=2v\tag{4}
$$

The new lag-one correlation is minus one half. A strong negative first autocorrelation after differencing can therefore reflect preprocessing. Compare forecasts on the restored scale.

## 4. Why avoid actual values from inside a fixed forecast horizon?

Adding a later realized level gives a refreshed forecast. This supplies information unavailable at the original issue date and can make its forecast errors look artificially small.

### If ordinary change errors are independent with variance four, what is the error variance at horizon five?

The five errors add. With zero covariance the variance is 20 and the standard deviation is $\sqrt{20}$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Difference order | persistence removed | trend remains | noise amplified |

**Strength.** Seasonal differences need only a lag buffer.

**Assumptions and limitations.** Overdifferencing creates serial dependence. Calendar changes can misalign phases.

**Time and space.** A seasonal difference or its inverse takes $O(1)$ work per step and $O(s)$ buffer space.

## 6. Experiment

Integrate seasonal differences recursively and with a triangular solve for more than one cycle.

<details>
<summary>Worked solution</summary>

The two forecasts must match. Reusing the initial anchors forever misses accumulated changes.

</details>

## 7. Problem set

1. Why avoid actual values from inside a fixed forecast horizon?
2. If ordinary change errors are independent with variance four, what is the error variance at horizon five?
3. Integrate seasonal differences recursively and with a triangular solve for more than one cycle.

[Open the problem set](../notebooks/48_differencing.ipynb) · [Seasonal ARIMA](../notes/02_sarima.md) · [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md) · [Stationarity Tests · ADF, KPSS and Phillips–Perron](../notes/47_stationarity_tests.md)

Further reading · [Stationarity and differencing](https://otexts.com/fpp3/stationarity.html) · [Time series decomposition](https://otexts.com/fpp3/decomposition.html)

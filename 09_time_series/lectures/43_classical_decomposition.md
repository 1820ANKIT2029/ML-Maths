# 09.6b · Classical Additive and Multiplicative Decomposition

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/43_classical_decomposition.md) · [Lecture](../lectures/43_classical_decomposition.md) · [Notebook](../notebooks/43_classical_decomposition.ipynb)

**Syllabus coverage.** Classical (additive, multiplicative)

## 1. Does seasonal amplitude stay fixed or grow with the level?

A shop may sell 20 extra items every Friday or 20 percent more than usual. In the first case subtract a seasonal effect. In the second divide by a seasonal factor.

![Classical Additive and Multiplicative Decomposition · Fixed addition and Fixed multiplier](../diagrams/43_classical_decomposition.svg)

The baseline increases by ten each cycle. Adding two and multiplying by 1.2 agree only in the first cycle.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y_t$ | observed series |
| $T_t$ | smooth trend |
| $S_j$ | seasonal component at phase j |
| $R_t$ | remainder |
| $p$ | period |
| $D$ | n by p phase indicator matrix |
| $a$ | detrended differences or ratios |

$$
y_t=T_t+S_{j(t)}+R_t\quad\text{or}\quad y_t=T_t S_{j(t)}R_t,\qquad j(t)=1+((t-1)\bmod p)\tag{1}
$$

In the additive model, averaging a full cycle cancels fixed seasonal effects exactly because their sum is zero. The remaining trend average approximates the local trend if it varies slowly, up to the averaged remainder. In the multiplicative model even a mean-one seasonal factor can interact with a varying trend. For even p average two adjacent p-term moving averages to center them on an observation. Keep rows with an available trend and form $a_t=y_t-T_t$ or $a_t=y_t/T_t$.

$$
b=(D^\top D)^{-1}D^\top a,\quad S_{\rm add}=b-\bar b\mathbf1,\quad S_{\rm mult}=b/\bar b\tag{2}
$$

Each row of D has a one at its phase. Every phase needs a retained observation for the inverse to exist. The diagonal of $D^\top D$ counts observations per phase, so least squares gives phase averages b. Use their mean $\bar b$ to enforce sum zero or mean one. Obtain remainders by subtraction or division, respectively. For the multiplicative calculation require a nonzero trend, nonzero $\bar b$ for normalization and nonzero seasonal factors for the remainders. Positive data and trend satisfy these constraints.

## 3. A worked example

Multiply **Phase averaging** by **Deviations**. Predict the dimensions of **Phase means** and compute its top-left entry.

![Phase averaging times Deviations gives Phase means](../diagrams/matrix/43_classical_decomposition.svg)

$$
\begin{bmatrix}1/2&0&1/2&0\\0&1/2&0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\\4\\-3\end{bmatrix}=\begin{bmatrix}3\\-2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (0)(-1) + (1/2)(4) + (0)(-3)=3$. Averages three and minus two have mean 0.5. The normalized seasonal effects are 2.5 and minus 2.5. With a trend of ten, the first fitted level becomes 12.5.

### How do we center an even-period moving average?

A four-term average is centered between observations. Average two adjacent four-term averages to align the result with an actual date.

$$
T_t=\frac{y_{t-2}+2y_{t-1}+2y_t+2y_{t+1}+y_{t+2}}8\tag{4}
$$

Each middle observation appears twice. On the sequence 2, 6, 2, 6, 2 the result is four. The outer pair represents the same seasonal phase and jointly receives one quarter of the weight.

## 4. Why impose a normalization?

A constant can move between trend and additive seasonality with no effect on their sum. A zero seasonal mean resolves this offset ambiguity.

### What does taking logs do to a positive multiplicative model?

The components add on the log scale. Exponentiating a mean log prediction gives a geometric mean and generally needs adjustment to estimate an arithmetic mean.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Period | length of a full cycle | phases mixed | too few repeats |

**Strength.** Seasonal effects are easy to explain in units or percentages.

**Assumptions and limitations.** Fixed phases miss changing seasonal patterns. Centered averages lose endpoint observations.

**Time and space.** Rolling sums and phase totals take $O(n+p)$ work and $O(p)$ auxiliary storage. Applying a seasonal factor costs $O(1)$ per date.

## 6. Experiment

Construct two positive seasonal series with the same rising trend. Compare within-cycle spreads using the known trend as a controlled example.

<details>
<summary>Worked solution</summary>

The additive spread stays at four. The multiplicative spread divided by level stays at 0.4.

</details>

## 7. Problem set

1. Why impose a normalization?
2. What does taking logs do to a positive multiplicative model?
3. Construct two positive seasonal series with the same rising trend. Compare within-cycle spreads using the known trend as a controlled example.

[Open the problem set](../notebooks/43_classical_decomposition.ipynb) · [STL · Seasonal and Trend Decomposition Using LOESS](../notes/42_stl.md) · [Deseasonalisation and Differencing](../notes/48_differencing.md)

Further reading · [Time series decomposition](https://otexts.com/fpp3/decomposition.html)

# 09.5a · Statistical Process Control · CUSUM and EWMA

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/35_spc.md) · [Lecture](../lectures/35_spc.md) · [Notebook](../notebooks/35_spc.ipynb)

**Syllabus coverage.** SPC (CUSUM, EWMA)

## 1. How can several small deviations provide stronger evidence than one large reading?

Imagine a filling machine dispensing a little too much in every bottle. A cumulative sum (CUSUM) chart accumulates departures from a reference level. An exponentially weighted moving average (EWMA) gives recent bottles more weight while retaining a decaying memory of older ones.

![Statistical Process Control · CUSUM and EWMA · CUSUM and Decision level](../diagrams/35_spc.svg)

With the strict greater-than rule the first alarm occurs at bottle seven.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x_t$ | reading at time t |
| $\mu,\sigma$ | baseline mean and positive standard deviation |
| $z_t$ | standardized reading |
| $k,h$ | allowance and decision level |
| $C_t^+,C_t^-$ | upper and lower cumulative evidence |
| $m_t,\lambda$ | smoothed reading and weight in (0,1] |

$$
z_t=(x_t-\mu)/\sigma,\qquad C_t^\pm=\max(0,C_{t-1}^\pm\pm z_t-k),\qquad m_t=\lambda z_t+(1-\lambda)m_{t-1}\tag{1}
$$

Start all states at zero. For a shift from $N(0,1)$ to $N(\delta,1)$ the Gaussian log density difference is $[z_t^2-(z_t-\delta)^2]/2=\delta z_t-\delta^2/2$ per independent reading. Divide by $\delta>0$ to obtain $k=\delta/2$. The best cumulative evidence over possible starting dates is the maximum suffix sum of $z_j-k$, allowing the empty suffix. Each nonempty suffix extends an earlier suffix by $z_t-k$, giving the upper recursion. Reverse the sign of $z$ for a downward shift. Signal if either sum exceeds $h$.

$$
m=Wz,\quad W_{tj}=\lambda(1-\lambda)^{t-j}\ \text{for }j\le t,\quad \operatorname{Var}(m_t)=\frac{\lambda}{2-\lambda}\left[1-(1-\lambda)^{2t}\right]\tag{2}
$$

Stack the first t readings into z. Entries above the diagonal of W are zero. With independent unit-variance readings the variance is $\lambda^2\sum_{r=0}^{t-1}(1-\lambda)^{2r}$. The geometric sum has denominator $1-(1-\lambda)^2=\lambda(2-\lambda)$, giving the displayed formula. Set EWMA limits at a calibrated multiple of its standard deviation. Serial correlation changes false-alarm rates, so check average time to alarm on healthy history.

## 3. A worked example

Multiply **EWMA weights** by **Readings**. Predict the dimensions of **EWMA** and compute its top-left entry.

![EWMA weights times Readings gives EWMA](../diagrams/matrix/35_spc.svg)

$$
\begin{bmatrix}1/2&0&0\\1/4&1/2&0\\1/8&1/4&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\0\\2\end{bmatrix}=\begin{bmatrix}1\\1/2\\5/4\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (0)(0) + (0)(2)=1$. A zero second observation halves the first smoothed value from one to one half. The third reading lifts the state to 1.25.

### How do we recover the steady-state EWMA variance?

Under independent standardized observations the cross term between the new reading and past state vanishes. Write v for the limiting variance on both sides of the recurrence.

$$
v=\lambda^2+(1-\lambda)^2v,\qquad v=\frac{\lambda}{2-\lambda}\tag{4}
$$

At weight 0.2 the variance is one ninth. Three steady-state standard deviations correspond to a raw smoothed magnitude of one. Early monitoring has a different variance.

## 4. Why keep a second CUSUM?

An upward sum resets repeatedly during a persistent drop. The lower sum accumulates the sign-reversed readings.

### How long until a constant z of 1 trips an upper chart with k equal to 0.5 and h equal to 3?

Evidence increases by half a unit per reading. Strict crossing takes seven readings.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Allowance k | shift size to ignore | noise accumulates | slow shifts disappear |

**Strength.** Constant memory supports live monitoring.

**Assumptions and limitations.** Baseline drift and seasonal cycles can mimic faults. Estimate the baseline before monitoring.

**Time and space.** Both charts use $O(1)$ work and space per update.

## 6. Experiment

Compare CUSUM and EWMA after a persistent unit shift.

<details>
<summary>Worked solution</summary>

CUSUM grows linearly while EWMA approaches one.

</details>

## 7. Problem set

1. Why keep a second CUSUM?
2. How long until a constant z of 1 trips an upper chart with k equal to 0.5 and h equal to 3?
3. Compare CUSUM and EWMA after a persistent unit shift.

[Open the problem set](../notebooks/35_spc.ipynb) · [Streaming Peaks Over Threshold · SPOT and DSPOT](../notes/38_spot.md) · [Change Points · PELT, BOCPD and ruptures](../notes/49_change_points.md)

Further reading · [NIST · CUSUM](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm) · [NIST · EWMA](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm)

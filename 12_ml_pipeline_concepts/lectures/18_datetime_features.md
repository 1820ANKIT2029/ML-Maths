# 12.7b · Datetime Features

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/18_datetime_features.md) · [Lecture](../lectures/18_datetime_features.md) · [Notebook](../notebooks/18_datetime_features.ipynb)

**Syllabus coverage.** Datetime Features (10)

## 1. Why are 23:00 and midnight close on a clock but far apart as integers?

An hour is a position on a cycle. Encode it by a point on a circle and keep elapsed duration as a separate variable. This lets the model represent recurring demand without a jump at midnight.

![Datetime Features · Hour 24 and hour zero have the same coordinates. Both features are needed to distinguish all phases.](../diagrams/18_datetime_features.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $t$ | elapsed time in fixed units |
| $P$ | period in those units |
| $\omega$ | angular frequency |
| $X$ | two-column harmonic design |
| $a,b$ | weights |

$$
\omega=2\pi/P,\quad X_{i:}=[\cos(\omega t_i),\sin(\omega t_i)],\quad \hat y=X[a,b]^\top\tag{1}
$$

Expanding a shifted cosine shows that the two coefficients encode any phase. Taking a dot product of two encoded times gives the cosine of their difference. Both points have unit norm, so

$$
\|\phi(t)-\phi(u)\|^2=2-2\cos(\omega(t-u))\tag{2}
$$

The distance depends only on phase difference modulo P. Calendar features must be known at prediction time. Measure real elapsed time on an unambiguous timeline.

## 3. A worked example

Multiply **Quarter turns** by **Coefficients**. Predict the shape of **Daily effect** and compute its top-left entry.

![Quarter turns times Coefficients gives Daily effect](../diagrams/matrix/18_datetime_features.svg)

$$
\begin{bmatrix}1&0\\0&1\\-1&0\\0&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}2\\1\\-2\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(1)=2$. At hours 0, 6, 12 and 18 the estimated effects are two, one, minus two and minus one.

### How big is the midnight gap?

Use the one-hour displacement on a 24-hour circle.

$$
d=2\sin(\pi/24)\approx0.261\tag{4}
$$

This is also the distance from hour zero to hour one. Raw integer distances would be 23 and one.

## 4. Why keep a trend column too?

The same hour on successive days has identical phase. A trend separates their long-term levels.

### Why might a local day have 23 hours?

A daylight-saving clock change can skip an hour. Calendar and elapsed-time features answer different questions.

### Recover the phase

For $P>0$ and $A=\sqrt{a^2+b^2}>0$, take $\delta=\operatorname{atan2}(b,a)$. Then $A\cos(\omega t-\delta)=a\cos(\omega t)+b\sin(\omega t)$. If $A=0$ all phases describe the same zero effect. A single sine and cosine represent one frequency. A general periodic pattern may require additional harmonics.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Harmonic order | cycle detail | misses peaks | noisy seasonal shapes |

**Strength.** Respects circular neighborhoods.

**Assumptions and limitations.** Fixed cycles miss moving holidays and local clock changes.

**Time and space.** For n timestamps and k harmonics computation and storage cost $O(nk)$.

| Method or check | How to use it |
|---|---|
| **Year** | Track long trends. |
| **Quarter** | Capture reporting cycles. |
| **Month** | Represent annual seasonality. |
| **Weekday** | Distinguish work patterns. |
| **Hour** | Encode clock phase. |
| **Weekend** | Use local working conventions. |
| **Holiday** | Use schedules available in advance. |
| **Elapsed time** | Subtract compatible timestamps. |
| **Recency** | Measure time since a prior event. |
| **Fourier pairs** | Add harmonics for repeated patterns. |

## 6. Experiment

Compute distances from midnight using circular and naive linear coordinates.

<details>
<summary>Worked solution</summary>

Hours one and 23 must be equally distant under the circular map.

</details>

## 7. Problem set

1. Why keep a trend column too?
2. Why might a local day have 23 hours?
3. Compute distances from midnight using circular and naive linear coordinates.

[Open the problem set](../notebooks/18_datetime_features.ipynb) · [Aggregation and Group Features](../notes/20_group_features.md) · [Time-Aware Splits](../notes/27_time_splits.md)

Further reading · [Time](https://otexts.com/fpp3/tscv.html) · [Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)

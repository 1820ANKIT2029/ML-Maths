# 12.7b · Datetime Features

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/18_datetime_features.md) · [Lecture](../lectures/18_datetime_features.md) · [Notebook](../notebooks/18_datetime_features.ipynb)

### 1. The Big Picture (What & Why)

**Why are 23:00 and midnight close on a clock but far apart as integers?**

An hour is a position on a cycle. Encode it by a point on a circle and keep elapsed duration as a separate variable. This lets the model represent recurring demand without a jump at midnight.

### 2. How It Works (Intuition & Algorithm)

~~~text
Resolve time zones and prediction cutoffs
      |
      v
Separate calendar phase from elapsed time
      |
      v
Encode complete cycles and validate forward
~~~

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

### 3. Visual / Diagram

![Datetime Features · Hour 24 and hour zero have the same coordinates. Both features are needed to distinguish all phases.](../diagrams/18_datetime_features.svg)

Hour 24 and hour zero have the same coordinates. Both features are needed to distinguish all phases.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Quarter turns** by **Coefficients**. Predict the shape of **Daily effect** and compute its top-left entry.

![Quarter turns times Coefficients gives Daily effect](../diagrams/matrix/18_datetime_features.svg)

$$
\begin{bmatrix}1&0\\0&1\\-1&0\\0&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}2\\1\\-2\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(1)=2$. At hours 0, 6, 12 and 18 the estimated effects are two, one, minus two and minus one.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Harmonic order | cycle detail | misses peaks | noisy seasonal shapes |

**Strength.** Respects circular neighborhoods.

**Assumptions and limitations.** Fixed cycles miss moving holidays and local clock changes.

**Time and space.** For n timestamps and k harmonics computation and storage cost $O(nk)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compute distances from midnight using circular and naive linear coordinates.

**Sanity check.** Hours one and 23 must be equally distant under the circular map.

[Open the problem set](../notebooks/18_datetime_features.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why keep a trend column too?**

<details>
<summary>Worked solution</summary>

The same hour on successive days has identical phase. A trend separates their long-term levels.

</details>

**Related topics.** [Aggregation and Group Features](../notes/20_group_features.md) · [Time-Aware Splits](../notes/27_time_splits.md)

Further reading · [Time](https://otexts.com/fpp3/tscv.html) · [Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)

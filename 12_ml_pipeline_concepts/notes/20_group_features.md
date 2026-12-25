# 12.7d · Aggregation and Group Features

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/20_group_features.md) · [Lecture](../lectures/20_group_features.md) · [Notebook](../notebooks/20_group_features.ipynb)

### 1. The Big Picture (What & Why)

**How do we calculate a customer's typical spend at the moment of prediction?**

An aggregate turns event history into one feature. The hard part is deciding which events were available. Computing a lifetime average over a complete export can expose future purchases.

### 2. How It Works (Intuition & Algorithm)

~~~text
Choose entity and observation cutoff
      |
      v
Select earlier available records
      |
      v
Aggregate with a cold-start policy
~~~

| Method or check | How to use it |
|---|---|
| **Count** | Measure activity volume. |
| **Sum** | Accumulate eligible amounts. |
| **Mean** | Estimate typical value. |
| **Dispersion** | Use past variance with sufficient history. |
| **Rolling statistic** | Restrict the horizon. |
| **Recency** | Track time since the last eligible event. |

### 3. Visual / Diagram

![Aggregation and Group Features · Orange is the current prediction. Only earlier teal values contribute. Restrict them further by customer ID and availability time.](../diagrams/20_group_features.svg)

Orange is the current prediction. Only earlier teal values contribute. Restrict them further by customer ID and availability time.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $g_i,t_i$ | group and prediction time |
| $u_j$ | availability time of value j |
| $A$ | eligibility matrix |
| $c$ | history counts |
| $y$ | event measurements |

$$
A_{ij}=\mathbf1[g_i=g_j,\ u_j<t_i],\quad c=A\mathbf1,\quad m_i=(Ay)_i/c_i\quad(c_i>0)\tag{1}
$$

Assume measurements arrive no earlier than their event. A strict cutoff excludes simultaneous records. For delayed outcomes use label availability time. Smooth sparse histories toward a baseline b available at the cutoff.

$$
m'_i=\frac{(Ay)_i+\alpha b}{c_i+\alpha}\tag{2}
$$

Positive prior count alpha defines the cold-start value. Use sorted cumulative statistics or an as-of join instead of materializing a dense matrix.

#### Worked example

Multiply **Eligible averages** by **Purchases**. Predict the shape of **Past means** and compute its top-left entry.

![Eligible averages times Purchases gives Past means](../diagrams/matrix/20_group_features.svg)

$$
\begin{bmatrix}0&0&0\\1&0&0\\1/2&1/2&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\8\\20\end{bmatrix}=\begin{bmatrix}0\\2\\5\end{bmatrix}\tag{3}
$$

The first entry is $(0)(2) + (0)(8) + (0)(20)=0$. The first zero is an empty-history placeholder. The third prediction uses the average five, excluding the current purchase of 20.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Prior count | pooling for small groups | unstable new users | distinct groups blurred |

**Strength.** Summaries can capture repeated behavior.

**Assumptions and limitations.** Improper cutoffs can make validation unrealistically strong.

**Time and space.** Sort n events in $O(n\log n)$ time and keep $O(g)$ running states for g groups.

### 6. Practical Checks & Companion Notebook

**Experiment.** Calculate a past-only mean per customer in a sorted event table. Change a future amount to test invariance.

**Sanity check.** Earlier features and the current feature must remain unchanged.

[Open the problem set](../notebooks/20_group_features.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why is a simple one-row shift sometimes unsafe?**

<details>
<summary>Worked solution</summary>

It may cross group boundaries or include a label that has not arrived.

</details>

**Related topics.** [Data Collection and Ingestion](../notes/02_ingestion.md) · [Categorical Encoding](../notes/09_encoding.md) · [Time-Aware Splits](../notes/27_time_splits.md)

Further reading · [Pandas](https://pandas.pydata.org/docs/user_guide/merging.html) · [Time](https://otexts.com/fpp3/tscv.html)

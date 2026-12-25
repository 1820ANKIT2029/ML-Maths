# 12.9b · Time-Aware Splits

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/27_time_splits.md) · [Lecture](../lectures/27_time_splits.md) · [Notebook](../notebooks/27_time_splits.ipynb)

### 1. The Big Picture (What & Why)

**When is a past observation still unavailable?**

A row indexed by Monday may have a target measured on Friday. At Wednesday's forecast origin the features exist but the target does not. Simulate the real information delay in every split.

### 2. How It Works (Intuition & Algorithm)

~~~text
Order rows by prediction time
      |
      v
Remove labels unavailable at the origin
      |
      v
Evaluate later forecast origins at the required horizon
~~~

| Method or check | How to use it |
|---|---|
| **Chronological holdout** | Train before a fixed cutoff. |
| **Expanding window** | Add all newly eligible history. |
| **Sliding window** | Limit history to recent dates. |
| **Rolling origin** | Repeat predictions at successive issue times. |
| **Gap split** | Leave out data with unavailable labels. |

### 3. Visual / Diagram

![Time-Aware Splits · One index separates training and validation. Whether this gap is sufficient depends on the horizon and reporting delay.](../diagrams/27_time_splits.svg)

One index separates training and validation. Whether this gap is sufficient depends on the horizon and reporting delay.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $t_i$ | prediction timestamp |
| $h,r$ | horizon and reporting delay |
| $T$ | forecast origin |
| $A$ | origin by row eligibility mask |
| $w$ | window duration |

$$
A_{Ti}=\mathbf1[t_i+h+r\le T]\mathbf1[t_i<T],\qquad A^{(w)}_{Ti}=A_{Ti}\mathbf1[t_i\ge T-w]\tag{1}
$$

The first condition enforces label availability, including labels released at T by convention. The second excludes the current row. A moving window discards old regimes. For diagnostic training means across origins use

$$
m=\operatorname{diag}(A\mathbf1)^{-1}Ay\tag{2}
$$

Each mean uses only accessible labels y. Skip empty windows. In a multi-step test decide in advance whether later inputs can refresh between predictions.

#### Worked example

Multiply **Eligible histories** by **Targets**. Predict the shape of **Training means** and compute its top-left entry.

![Eligible histories times Targets gives Training means](../diagrams/matrix/27_time_splits.svg)

$$
\begin{bmatrix}1/2&1/2&0&0\\1/3&1/3&1/3&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\5\\10\\50\end{bmatrix}=\begin{bmatrix}4\\6\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(3) + (1/2)(5) + (0)(10) + (0)(50)=4$. The means are four and six. The future target 50 cannot influence either.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window size | memory of older regimes | high variance | stale patterns |

**Strength.** Mirrors actual forecasting operations.

**Assumptions and limitations.** Overlapping horizons induce correlated forecast errors.

**Time and space.** K origins require K fits. Sorted index cutoffs can be found in $O(K\log n)$ time and $O(K)$ boundary storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Build expanding splits for three-step labels with one additional step of delay.

**Sanity check.** Verify the latest training label arrival is no later than each validation start.

[Open the problem set](../notebooks/27_time_splits.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is one row of gap always one day?**

<details>
<summary>Worked solution</summary>

Only for daily data without skips. Irregular observations require timestamp comparisons.

</details>

**Related topics.** [Datetime Features](../notes/18_datetime_features.md) · [Aggregation and Group Features](../notes/20_group_features.md) · [Specialized Cross-Validation](../notes/31_specialized_cv.md)

Further reading · [Time](https://otexts.com/fpp3/tscv.html) · [CV](https://scikit-learn.org/stable/modules/cross_validation.html)

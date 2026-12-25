# 12.9b · Time-Aware Splits

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/27_time_splits.md) · [Lecture](../lectures/27_time_splits.md) · [Notebook](../notebooks/27_time_splits.ipynb)

**Syllabus coverage.** Time-Aware Splits (5)

## 1. When is a past observation still unavailable?

A row indexed by Monday may have a target measured on Friday. At Wednesday's forecast origin the features exist but the target does not. Simulate the real information delay in every split.

![Time-Aware Splits · One index separates training and validation. Whether this gap is sufficient depends on the horizon and reporting delay.](../diagrams/27_time_splits.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Eligible histories** by **Targets**. Predict the shape of **Training means** and compute its top-left entry.

![Eligible histories times Targets gives Training means](../diagrams/matrix/27_time_splits.svg)

$$
\begin{bmatrix}1/2&1/2&0&0\\1/3&1/3&1/3&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\5\\10\\50\end{bmatrix}=\begin{bmatrix}4\\6\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(3) + (1/2)(5) + (0)(10) + (0)(50)=4$. The means are four and six. The future target 50 cannot influence either.

### How large must an index gap be?

For unit-spaced dates the last training index is $T-g-1$. Require its label by T.

$$
T-g-1+h+r\le T\quad\Rightarrow\quad g\ge h+r-1\tag{4}
$$

For a three-step horizon and one-step delay leave at least three rows unused.

## 4. Is one row of gap always one day?

Only for daily data without skips. Irregular observations require timestamp comparisons.

### Why fit scalers independently?

Later means and ranges reveal the future distribution even without labels.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window size | memory of older regimes | high variance | stale patterns |

**Strength.** Mirrors actual forecasting operations.

**Assumptions and limitations.** Overlapping horizons induce correlated forecast errors.

**Time and space.** K origins require K fits. Sorted index cutoffs can be found in $O(K\log n)$ time and $O(K)$ boundary storage.

| Method or check | How to use it |
|---|---|
| **Chronological holdout** | Train before a fixed cutoff. |
| **Expanding window** | Add all newly eligible history. |
| **Sliding window** | Limit history to recent dates. |
| **Rolling origin** | Repeat predictions at successive issue times. |
| **Gap split** | Leave out data with unavailable labels. |

## 6. Experiment

Build expanding splits for three-step labels with one additional step of delay.

<details>
<summary>Worked solution</summary>

Verify the latest training label arrival is no later than each validation start.

</details>

## 7. Problem set

1. Is one row of gap always one day?
2. Why fit scalers independently?
3. Build expanding splits for three-step labels with one additional step of delay.

[Open the problem set](../notebooks/27_time_splits.ipynb) · [Datetime Features](../notes/18_datetime_features.md) · [Aggregation and Group Features](../notes/20_group_features.md) · [Specialized Cross-Validation](../notes/31_specialized_cv.md)

Further reading · [Time](https://otexts.com/fpp3/tscv.html) · [CV](https://scikit-learn.org/stable/modules/cross_validation.html)

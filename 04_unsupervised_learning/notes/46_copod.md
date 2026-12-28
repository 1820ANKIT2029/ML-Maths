# 04.6.e · COPOD

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/46_copod.ipynb)

## 1. What danger is invisible to a sum of marginal surprises?

Two meters usually rise together. One suddenly rises while the other falls. Both readings are individually common, yet the combination is unusual.

COPOD combines empirical marginal tail evidence into an anomaly score.

```text
left and right tail surprises
       |                 |
skew-selected tail    average -> take larger -> sum
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $L,R$ | Negative log lower and upper empirical probabilities, $q\times d$ |
| $s_j$ | Sign of training skewness |
| $U$ | Skew-selected evidence matrix |
| $O$ | Combined contributions |

$$
U_{:j}=\begin{cases}L_{:j}&s_j<0\\R_{:j}&s_j>0\\L_{:j}+R_{:j}&s_j=0\end{cases}\qquad\tag{1}
$$

Each observation produces one surprise value per side of each feature. A small tail probability $p$ gives a large positive value $-\log p$. The skew sign refers to a feature across the training population, not to an individual row.

$$
O=\max(U,(L+R)/2),\qquad a=O\mathbf1_d\qquad\tag{2}
$$

Count reference values at most and at least the query value, divide each count by $n$, then apply negative logs. The lab floors each probability at $m/n$ for minimum count $m=1$ or $6$ and uses nonconstant features so skewness is defined. The two inclusive probabilities before flooring sum to $1$ plus the fraction tied at the query. Adding surprises corresponds to taking the negative log of a product. The maximum is elementwise. This PyOD-style score is a ranking statistic rather than a fitted joint probability.

## 3. A rectangle identity for additive scores

Freeze the reference sample and let $f$ and $g$ be the resulting two feature contributions. The score $a(x,y)=f(x)+g(y)$ satisfies

$$
a(u,u)+a(v,v)=a(u,v)+a(v,u)\qquad\tag{3}
$$

for any two levels $u,v$. Each side contains the same four terms. If both diagonal combinations are normal, the two off-diagonal combinations cannot both score above both normal ones. This limitation holds even when marginal skewness is measured perfectly.

## 4. A worked example

![Tail evidence multiplied by Ones gives Anomaly score.](../diagrams/46_copod.svg)

Find entry $(1,1)$ of **Anomaly score**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}2&1\\1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}3\\1\end{bmatrix}\qquad\tag{4}
$$

For two right-skewed features, suppose 1,353 and 3,679 of 10,000 reference rows lie above their respective queries with no ties. Then $R\approx(2.000,1.000)$ and $L\approx(0.145,0.459)$. Both right-tail surprises exceed their mean-tail alternatives, giving the displayed first row after rounding. The matrix uses rounded scores.

The second row needs ties. Without ties the two tail probabilities sum to one, so their product is at most $1/4$. That gives $(L+R)/2\ge\log 2>1/2$. Instead, suppose each feature has 3,935 observations below the second query, 2,130 equal to it and 3,935 above it. Both inclusive tails have probability $0.6065$, so each contribution is $-\log(0.6065)\approx0.50005$.

## 5. Algorithm and assumptions

1. Build sorted feature references.
2. Compute lower and upper tail surprises.
3. Combine skew-aware evidence and sum across columns.

**When to use it.** Numeric tables with unusual one-sided tails. Reference ranks and skew directions are stable.

**A point to watch.** A marginal tail sum does not model arbitrary dependence.

## 6. Experimental design

**Preprocessing Required:** Keep numeric units consistent. Fit any standardization only on the reference sample.

**Evaluation design:** Fit the score on reference observations, then set the alarm threshold using separate calibration rows. Measure false alarms and detection on a third sample. Larger lab scores indicate greater abnormality.

**Sanity Check:** Inspect which columns contribute most and compare with ECOD.

**Question for the experiment.** Does a larger probability floor change which observations tie at the high end? Compare the rankings and calibrated recall.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tail floor | Maximum surprise | Infinite unseen scores | Flattens extremes |
| Alarm quantile | Alert budget | Too many flags | Misses extremes |

**Strengths (Pros):**

- Rank-based scales
- Per-feature explanations

**Weaknesses (Cons):**

- Redundant columns double count
- Misses joint-only anomalies

**Time & Space Complexity:** Sorted references take $O(dn\log n)$ time and $O(nd)$ memory. Binary searches cost $O(d\log n)$ per new row.

</details>

## 7. Problems

1. How large can one nonzero-skew marginal surprise be with the lab floor $1/n$?
2. Show that no additive two-feature score can separate both mismatched pairs from both matched pairs by a single upper threshold.
3. Compute right-skew COPOD contributions at two tail levels. Check the rectangle identity numerically.

<details>
<summary>Solution to problem 1</summary>

A single tail contributes at most $-\log(1/n)=\log n$. More distant records may tie.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/46_copod.ipynb) · [Elliptic Envelope](45_elliptic_envelope.md) · [ECOD](47_ecod.md)

The scoring convention follows the [PyOD COPOD implementation](https://pyod.readthedocs.io/en/latest/_modules/pyod/models/copod.html). The lab freezes the training ranks and floors unseen tail probabilities.

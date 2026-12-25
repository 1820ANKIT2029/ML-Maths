# 12.4c · Outlier Detection and Treatment

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_outliers.md) · [Lecture](../lectures/06_outliers.md) · [Notebook](../notebooks/06_outliers.ipynb)

### 1. The Big Picture (What & Why)

**Can a valid rare event look like a recording error?**

A high order total might be a unit error or a genuine wholesale order. Detection ranks unusual observations. Investigation determines whether to correct, cap, retain or model them separately.

### 2. How It Works (Intuition & Algorithm)

~~~text
Inspect units and tail behavior
      |
      v
Fit robust reference statistics on training data
      |
      v
Flag new observations and assess downstream sensitivity
~~~

| Method or check | How to use it |
|---|---|
| **Z-score** | Center by mean and divide by standard deviation. |
| **Modified z-score** | Center by median and scale by MAD. |
| **IQR** | Measure central spread with quartiles. |
| **Tukey** | Flag outside an IQR multiple. |
| **Winsorization** | Clip to fixed quantiles. |
| **Log** | Compress positive right tails. |
| **Isolation forest** | Short average isolation paths indicate anomalies. |
| **LOF** | Compare local density with neighbors. |
| **DBSCAN** | Inspect noise outside dense clusters. |
| **Elliptic envelope** | Estimate robust elliptical support. |
| **One-class SVM** | Learn a kernel boundary around reference data. |
| **Mahalanobis** | Account for covariance and scale. |

### 3. Visual / Diagram

![Outlier Detection and Treatment · The last observation is clipped to eight. The altered mean should be reported separately from the raw mean.](../diagrams/06_outliers.svg)

The last observation is clipped to eight. The altered mean should be reported separately from the raw mean.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n rows of d measurements |
| $\mu,S$ | reference mean and covariance |
| $Z$ | rows centered at the mean |
| $m$ | median |
| $MAD$ | median absolute deviation |

$$
d_i^2=(ZS^{-1}Z^\top)_{ii},\quad Z=X-\mathbf1\mu^\top,\qquad z_i^*=\frac{0.67449(x_i-m)}{\mathrm{MAD}}\tag{1}
$$

Mahalanobis distance measures displacement in covariance-adjusted coordinates. Solve using a covariance factor. Regularize singular estimates. The modified z-score is univariate and needs a fallback if MAD is zero. For lower and upper training bounds l and u, winsorization applies

$$
x_i'=\min(u,\max(l,x_i))\tag{2}
$$

This minimizes squared distance from the original value subject to staying in the interval. Fit bounds inside folds. Keep genuine extremes in evaluation so errors on them remain visible.

#### Worked example

Multiply **Precision** by **Centered points**. Predict the shape of **Adjusted points** and compute its top-left entry.

![Precision times Centered points gives Adjusted points](../diagrams/matrix/06_outliers.svg)

$$
\begin{bmatrix}1/4&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4&0\\0&3\end{bmatrix}=\begin{bmatrix}1&0\\0&3\end{bmatrix}\tag{3}
$$

The first entry is $(1/4)(4) + (0)(0)=1$. Columnwise dot products with the original displacements give squared distances four and nine. Larger raw displacement can be less unusual in a high-variance direction.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tail fraction | expected flagged proportion | missed errors | valid cases flagged |

**Strength.** Robust rules resist a few extreme records.

**Assumptions and limitations.** Rare populations can be overflagged. Review subgroup rates.

**Time and space.** Dense covariance fitting costs $O(nd^2+d^3)$ work and $O(d^2)$ state.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare training-fitted standard and robust scores on a contaminated sample.

**Sanity check.** Inspect how a large contaminant changes the reference scale.

[Open the problem set](../notebooks/06_outliers.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why can ordinary z-scores miss extremes?**

<details>
<summary>Worked solution</summary>

An extreme observation inflates the standard deviation used to judge itself.

</details>

**Related topics.** [Noise Reduction](../notes/07_noise_reduction.md) · [Univariate Analysis](../notes/13_univariate.md)

Further reading · [Anomalies](https://scikit-learn.org/stable/modules/outlier_detection.html) · [Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)

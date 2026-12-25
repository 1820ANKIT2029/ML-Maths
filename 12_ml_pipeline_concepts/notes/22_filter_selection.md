# 12.8a · Filter Methods

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/22_filter_selection.md) · [Lecture](../lectures/22_filter_selection.md) · [Notebook](../notebooks/22_filter_selection.ipynb)

### 1. The Big Picture (What & Why)

**Can we remove weak features before fitting an expensive model?**

Filters rank features using a statistic such as variance or association with the target. They are fast enough for large vocabularies. A feature with no marginal association can still matter in combination.

### 2. How It Works (Intuition & Algorithm)

~~~text
Fit a score per column inside the fold
      |
      v
Choose a cutoff on validation performance
      |
      v
Apply selected column indices unchanged
~~~

| Method or check | How to use it |
|---|---|
| **Variance** | Remove constants. |
| **Missing fraction** | Identify uninformative coverage. |
| **Dominant frequency** | Inspect near constants. |
| **Pearson** | Rank linear effects. |
| **Spearman** | Rank monotone relationships. |
| **Kendall** | Compare concordance. |
| **Chi-square** | Use nonnegative counts for categorical targets. |
| **ANOVA F** | Compare class means. |
| **Regression F** | Assess one linear predictor. |
| **Mutual information** | Estimate general dependence. |
| **Information gain ratio** | Normalize gain by split entropy. |
| **Fisher score** | Compare between and within group variation. |
| **ReliefF** | Compare nearby hits and misses. |
| **mRMR** | Reward relevance and penalize redundancy. |

### 3. Visual / Diagram

![Filter Methods · An illustrative threshold retains two columns. The cutoff itself must be selected without the test labels.](../diagrams/22_filter_selection.svg)

An illustrative threshold retains two columns. The cutoff itself must be selected without the test labels.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Z$ | centered unit-length feature columns |
| $u$ | centered unit-length target |
| $r$ | Pearson coefficients |
| $n$ | observations |
| $S_k$ | selector for k columns |

$$
r=Z^\top u,\qquad F_j=\frac{(n-2)r_j^2}{1-r_j^2},\quad X'=XS_k\tag{1}
$$

For single-predictor least squares with intercept, explained variance fraction is squared correlation. Divide explained sum of squares by residual mean square to obtain the F statistic. Classical p-values require suitable independent Gaussian errors. For discrete nonlinear dependence consider mutual information.

$$
I(X;Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}\tag{2}
$$

This compares the joint distribution with independence. Estimation can be biased with sparse categories. Handle constants before normalizing. Never prefilter using all labels before cross-validation.

#### Worked example

Multiply **Centered features transpose** by **Centered target**. Predict the shape of **Cross products** and compute its top-left entry.

![Centered features transpose times Centered target gives Cross products](../diagrams/matrix/22_filter_selection.svg)

$$
\begin{bmatrix}-1&0&1\\1&-2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\0\\1\end{bmatrix}=\begin{bmatrix}2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(-1)(-1) + (0)(0) + (1)(1)=2$. The first feature aligns perfectly with the target after normalization. The second has zero linear correlation.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Selected count | retained signals | interactions lost | noise retained |

**Strength.** Many filters avoid repeated model fitting.

**Assumptions and limitations.** Redundant variables can monopolize the top ranks.

**Time and space.** Correlations cost $O(nd)$ work and $O(d)$ accumulators. Sorting adds $O(d\log d)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Choose the retained count with regression F tests inside cross-validation.

**Sanity check.** Compare held-out error only once after selection.

[Open the problem set](../notebooks/22_filter_selection.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can mutual information find every useful input?**

<details>
<summary>Worked solution</summary>

No. Independent fair bits each have zero marginal information about their XOR even though the pair determines it.

</details>

**Related topics.** [Bivariate and Multivariate Analysis](../notes/14_multivariate.md) · [Wrapper Methods](../notes/23_wrapper_selection.md) · [Data Leakage Prevention](../notes/29_leakage.md)

Further reading · [Selection](https://scikit-learn.org/stable/modules/feature_selection.html)

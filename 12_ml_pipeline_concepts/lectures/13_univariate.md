# 12.6a · Univariate Analysis

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/13_univariate.md) · [Lecture](../lectures/13_univariate.md) · [Notebook](../notebooks/13_univariate.ipynb)

**Syllabus coverage.** Univariate Analysis (12 items)

## 1. What does a single column reveal before modeling?

A delivery-time average can hide skew, two service tiers or a pile of exact zeros. Examine the empirical distribution on the training sample before deciding how to summarize or transform a variable.

![Univariate Analysis · Only the largest of four values changes. The empirical cumulative curves agree until the old maximum.](../diagrams/13_univariate.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x$ | n observed values |
| $F_n$ | empirical cumulative distribution |
| $H$ | bin by observation indicator matrix |
| $c$ | bin counts |
| $\bar x$ | sample mean |

$$
F_n(t)=\frac1n\sum_i\mathbf1[x_i\le t],\quad c=H\mathbf1,\qquad \bar x=\mathbf1^\top x/n\tag{1}
$$

The empirical distribution assigns equal mass to each observed row. Bin fractions sum to one with mutually exclusive exhaustive bins. Divide by bin width if plotting density. Center observations with J before measuring spread.

$$
J=I-\mathbf1\mathbf1^\top/n,\qquad s^2=x^\top Jx/(n-1)\tag{2}
$$

The centering matrix is symmetric and idempotent. Its quadratic form sums squared deviations. The divisor estimates population variance without bias for independent identically distributed observations with finite variance.

## 3. A worked example

Multiply **Centering** by **Readings**. Predict the shape of **Deviations** and compute its top-left entry.

![Centering times Readings gives Deviations](../diagrams/matrix/13_univariate.svg)

$$
\begin{bmatrix}2/3&-1/3&-1/3\\-1/3&2/3&-1/3\\-1/3&-1/3&2/3\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\6\end{bmatrix}=\begin{bmatrix}-2\\-1\\3\end{bmatrix}\tag{3}
$$

The first entry is $(2/3)(1) + (-1/3)(2) + (-1/3)(6)=-2$. The deviations sum to zero. Their squared sum is 14 and the sample variance is seven.

### How much can a single replacement change the mean?

Replace one value a with b and leave all other values unchanged.

$$
\bar x'=\bar x+(b-a)/n\tag{4}
$$

Replacing six by 60 in the example raises the mean from three to 21. The median stays two.

## 4. Why compare mean with median?

Their response to tail observations differs. A gap motivates inspecting the distribution.

### Can a histogram establish two populations?

No. Binning can create apparent modes. Check different widths and relevant groups.

### Why one degree of freedom is lost

For $n>1$, $J^2=J$ because $\mathbf1^\top\mathbf1=n$, so $x^\top Jx=\|Jx\|^2$. If the common population mean is $\mu$ and variance is $\sigma^2$, expand
$$
\sum_i(x_i-\bar x)^2=\sum_i(x_i-\mu)^2-n(\bar x-\mu)^2.
$$
Independence gives $\operatorname{Var}(\bar x)=\sigma^2/n$. Taking expectations leaves $n\sigma^2-\sigma^2=(n-1)\sigma^2$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Histogram width | visible detail | spurious peaks | modes hidden |

**Strength.** Few assumptions are needed.

**Assumptions and limitations.** Missing records and repeated subjects can distort empirical proportions.

**Time and space.** Streaming moments use $O(n)$ time and constant memory. Sorting for exact quantiles costs $O(n\log n)$ time.

| Method or check | How to use it |
|---|---|
| **Type** | Distinguish numeric codes from magnitudes. |
| **Count** | Record the denominator. |
| **Missing rate** | Include absent readings in the denominator. |
| **Distinct values** | Detect constants and identifiers. |
| **Mode** | Check common defaults. |
| **Mean** | Estimate the arithmetic center. |
| **Median** | Locate the middle rank. |
| **Variance** | Measure quadratic spread. |
| **Quantiles** | Inspect tails and IQR. |
| **Skewness** | Describe asymmetry. |
| **Histogram** | Compare several bin widths. |
| **ECDF** | Read proportions below operational thresholds. |

## 6. Experiment

Track mean and median as one reading increases and verify the sample variance formula.

<details>
<summary>Worked solution</summary>

The mean should increase linearly while the median stays fixed.

</details>

## 7. Problem set

1. Why compare mean with median?
2. Can a histogram establish two populations?
3. Track mean and median as one reading increases and verify the sample variance formula.

[Open the problem set](../notebooks/13_univariate.ipynb) · [Outlier Detection and Treatment](../notes/06_outliers.md) · [Bivariate and Multivariate Analysis](../notes/14_multivariate.md) · [Data Profiling and Reporting](../notes/16_profiling.md)

Further reading · [EDA](https://www.itl.nist.gov/div898/handbook/eda/eda.htm)

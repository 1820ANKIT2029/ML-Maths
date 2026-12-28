# 12.8a · Filter Methods

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/22_filter_selection.md) · [Lecture](../lectures/22_filter_selection.md) · [Notebook](../notebooks/22_filter_selection.ipynb)

**Syllabus coverage.** Filter Methods (14)

## 1. Can we remove weak features before fitting an expensive model?

Filters rank features using a statistic such as variance or association with the target. They are fast enough for large vocabularies. A feature with no marginal association can still matter in combination.

![Filter Methods · An illustrative threshold retains two columns. The cutoff itself must be selected without the test labels.](../diagrams/22_filter_selection.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Centered features transpose** by **Centered target**. Predict the shape of **Cross products** and compute its top-left entry.

![Centered features transpose times Centered target gives Cross products](../diagrams/matrix/22_filter_selection.svg)

$$
\begin{bmatrix}-1&0&1\\1&-2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\0\\1\end{bmatrix}=\begin{bmatrix}2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(-1)(-1) + (0)(0) + (1)(1)=2$. The first feature aligns perfectly with the target after normalization. The second has zero linear correlation.

### How does sample size affect a fixed correlation?

Take absolute correlation one half and substitute in the F formula.

$$
F=(n-2)/3\tag{4}
$$

At n equal to 32 the statistic is ten. The measured effect size remains one half.

## 4. Can mutual information find every useful input?

No. Independent fair bits each have zero marginal information about their XOR even though the pair determines it.

### How can multiple testing mislead?

With many null columns some chance associations look strong. Adjust tests or validate the entire selection procedure.

### When is the test statistic finite?

For $n>2$ and nonconstant columns, let $z$ and $u$ be the centered unit feature and response. The fitted centered response is $z(z^\top u)=rz$. Its squared norm is $r^2$, leaving $1-r^2$ by orthogonality. A slope uses one degree of freedom and fitting an intercept and slope leaves $n-2$ for residuals. The ratio is $r^2/[(1-r^2)/(n-2)]$. At $|r|=1$ the residual mean square vanishes, as in the first worked column. The ratio has no finite value there. A classical null $F_{1,n-2}$ test assumes a fixed design and independent, homoskedastic Gaussian errors with positive variance.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Selected count | retained signals | interactions lost | noise retained |

**Strength.** Many filters avoid repeated model fitting.

**Assumptions and limitations.** Redundant variables can monopolize the top ranks.

**Time and space.** Correlations cost $O(nd)$ work and $O(d)$ accumulators. Sorting adds $O(d\log d)$.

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

## 6. Experiment

Choose the retained count with regression F tests inside cross-validation.

<details>
<summary>Worked solution</summary>

Compare held-out error only once after selection.

</details>

## 7. Problem set

1. Can mutual information find every useful input?
2. How can multiple testing mislead?
3. Choose the retained count with regression F tests inside cross-validation.

[Open the problem set](../notebooks/22_filter_selection.ipynb) · [Bivariate and Multivariate Analysis](../notes/14_multivariate.md) · [Wrapper Methods](../notes/23_wrapper_selection.md) · [Data Leakage Prevention](../notes/29_leakage.md)

Further reading · [Selection](https://scikit-learn.org/stable/modules/feature_selection.html)

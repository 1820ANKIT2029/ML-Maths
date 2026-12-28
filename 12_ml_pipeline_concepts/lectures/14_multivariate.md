# 12.6b · Bivariate and Multivariate Analysis

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/14_multivariate.md) · [Lecture](../lectures/14_multivariate.md) · [Notebook](../notebooks/14_multivariate.ipynb)

**Syllabus coverage.** Bivariate & Multivariate Analysis (12 items)

## 1. Can two variables appear related only because both track another variable?

Sales and visits may increase together during holidays. Compare their overall relationship with the association remaining after accounting for a calendar variable. This helps identify confounding and redundant features.

![Bivariate and Multivariate Analysis · Both groups decline with input. Sampling mostly low inputs from A and high inputs from B can reverse the pooled association.](../diagrams/14_multivariate.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d features |
| $J$ | centering operator |
| $S$ | sample covariance |
| $D$ | diagonal of positive feature variances |
| $Z$ | full-rank control matrix including intercept |

$$
S=\frac{X^\top JX}{n-1},\quad J=I-\mathbf1\mathbf1^\top/n,\qquad R=D^{-1/2}SD^{-1/2}\tag{1}
$$

Dividing each covariance by the product of standard deviations gives Pearson correlation. To compare columns x and y after removing linear effects of Z, project both onto the residual space.

$$
M=I-Z(Z^\top Z)^{-1}Z^\top,\quad r_{xy\cdot Z}=\frac{x^\top My}{\sqrt{x^\top Mx\,y^\top My}}\tag{2}
$$

The formula follows because M is symmetric and idempotent. Use least squares to compute residuals without building M. Both residual variances must be positive. A partial association need not be causal.

## 3. A worked example

Multiply **Centered transpose** by **Centered rows**. Predict the shape of **Scatter** and compute its top-left entry.

![Centered transpose times Centered rows gives Scatter](../diagrams/matrix/14_multivariate.svg)

$$
\begin{bmatrix}-1&0&1\\1&-2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&1\\0&-2\\1&1\end{bmatrix}=\begin{bmatrix}2&0\\0&6\end{bmatrix}\tag{3}
$$

The first entry is $(-1)(-1) + (0)(0) + (1)(1)=2$. The off-diagonal is zero despite a deterministic U-shaped pattern. Linear correlation misses this dependence.

### How does pooling create a reversal?

Let g denote a group. Decompose both variables into group means and within-group deviations.

$$
\operatorname{Cov}(X,Y)=E[\operatorname{Cov}(X,Y\mid g)]+\operatorname{Cov}(E[X\mid g],E[Y\mid g])\tag{4}
$$

Within-group covariance minus one and between-group covariance four give pooled covariance three.

## 4. Does zero Pearson correlation imply independence?

Only under additional conditions such as joint Gaussianity. Inspect nonlinear patterns.

### Why can pairwise missing-data handling be problematic?

Each covariance can use a different set of observations, so the resulting matrix may fail positive semidefiniteness.

### Where the cross terms go

Let $\mu_X(g)=E[X\mid g]$ and $e_X=X-\mu_X(g)$, with analogous quantities for $Y$. In the centered product, $E[e_X(\mu_Y(g)-E[Y])]=0$ by conditioning on $g$. The other mixed term vanishes for the same reason. The remaining terms are $E[e_X e_Y]=E[\operatorname{Cov}(X,Y\mid g)]$ and the covariance of the conditional means. For an empirical population, weight each group by its frequency and use population divisors throughout.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Control count | adjustment complexity | residual confounding | unstable residuals |

**Strength.** Joint summaries expose redundancy.

**Assumptions and limitations.** Controlling a consequence of both variables can create spurious association.

**Time and space.** Dense covariance costs $O(nd^2)$ work and $O(d^2)$ storage.

| Method or check | How to use it |
|---|---|
| **Scatter** | Look for curves. |
| **Covariance** | Inspect units and signs. |
| **Pearson** | Measure linear association. |
| **Spearman** | Compare ranks. |
| **Kendall** | Count concordant pairs. |
| **Contingency** | Tabulate category pairs. |
| **Chi-square** | Compare observed counts with independence. |
| **Cramér V** | Scale categorical association. |
| **Grouped summaries** | Compare conditional centers. |
| **Interaction** | Inspect changes in slopes. |
| **Partial correlation** | Remove linear controls. |
| **VIF** | Measure coefficient variance inflation. |

## 6. Experiment

Construct two declining groups with a positive pooled association and remove the group means.

<details>
<summary>Worked solution</summary>

The sign should reverse after adjustment.

</details>

## 7. Problem set

1. Does zero Pearson correlation imply independence?
2. Why can pairwise missing-data handling be problematic?
3. Construct two declining groups with a positive pooled association and remove the group means.

[Open the problem set](../notebooks/14_multivariate.ipynb) · [Univariate Analysis](../notes/13_univariate.md) · [Filter Methods](../notes/22_filter_selection.md)

Further reading · [EDA](https://www.itl.nist.gov/div898/handbook/eda/eda.htm) · [Linear](https://scikit-learn.org/stable/modules/linear_model.html)

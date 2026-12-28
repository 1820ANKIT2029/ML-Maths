# 12.8c · Embedded Feature Selection

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/24_embedded_selection.md) · [Lecture](../lectures/24_embedded_selection.md) · [Notebook](../notebooks/24_embedded_selection.ipynb)

**Syllabus coverage.** Embedded Methods (10)

## 1. How does a model discard variables while fitting?

Embedded methods learn importance as part of fitting. The lasso can set coefficients exactly to zero by charging for their absolute sizes. Tree models select features by how much a split improves the current objective.

![Embedded Feature Selection · For orthonormal standardized columns with initial scores four and two, the weaker coefficient reaches zero first.](../diagrams/24_embedded_selection.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | centered n by d design |
| $y$ | centered targets |
| $w$ | coefficients |
| $\lambda$ | penalty |
| $z$ | univariate correlations scaled by n |

$$
J(w)=\frac1{2n}\|y-Xw\|^2+\lambda\sum_j|w_j|,\qquad z=X^\top y/n\tag{1}
$$

If $X^\top X/n=I$, expand the square and complete it separately for each coordinate. The scalar loss is half the squared distance to z plus the absolute penalty. At zero the one-sided derivatives are $-z_j-\lambda$ and $-z_j+\lambda$. They straddle zero only when $|z_j|\le\lambda$.

$$
w_j^*=\operatorname{sign}(z_j)\max(|z_j|-\lambda,0)\tag{2}
$$

For correlated columns, coordinate descent applies the same idea to partial residuals with a scale correction. Tune the penalty inside folds. Inspect stability across resamples before interpreting selected features.

## 3. A worked example

Multiply **Normalized transpose** by **Targets**. Predict the shape of **Scores** and compute its top-left entry.

![Normalized transpose times Targets gives Scores](../diagrams/matrix/24_embedded_selection.svg)

$$
\begin{bmatrix}1/2&-1/2\\1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}6\\-2\end{bmatrix}=\begin{bmatrix}4\\2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(6) + (-1/2)(-2)=4$. Scores are four and two for this orthogonal design without an intercept. At penalty three the coefficients become one and zero.

### Why can zero minimize an absolute-value penalty?

At zero the subgradient of absolute value ranges from minus one to one.

$$
0\in-z_j+\lambda[-1,1]\iff |z_j|\le\lambda\tag{4}
$$

A small data gradient can be balanced exactly by the penalty.

## 4. Does ridge set weak coefficients exactly to zero?

Generally no. Its derivative shrinks continuously, so a separate threshold is needed for selection.

### Why distrust impurity importance alone?

Many possible split thresholds can favor high-cardinality features. Check generalization with held-out permutation importance.

### Check the sign of each candidate

With $X^\top X/n=I$, dropping constants leaves $\sum_j[(w_j-z_j)^2/2+\lambda|w_j|]$. On the positive branch solve $w_j-z_j+\lambda=0$, which is feasible only for $z_j>\lambda$. On the negative branch solve $w_j-z_j-\lambda=0$, feasible only for $z_j<-\lambda$. The subgradient condition covers both equalities. Strict quadratic curvature gives a unique solution for $\lambda\ge0$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Penalty | shrinkage strength | dense noisy model | signal removed |

**Strength.** Joins selection to optimization.

**Assumptions and limitations.** Correlated alternatives can exchange importance across folds.

**Time and space.** With maintained residuals one dense lasso sweep costs $O(nd)$ work and $O(n+d)$ auxiliary storage.

| Method or check | How to use it |
|---|---|
| **Lasso** | Penalize absolute coefficients. |
| **Elastic net** | Combine L1 and L2 costs. |
| **L1 logistic** | Use sparsity with log loss. |
| **Linear SVM with L1** | Select via a sparse margin model. |
| **Group lasso** | Drop related blocks jointly. |
| **Adaptive lasso** | Use pilot estimates for penalty weights. |
| **Sparse group lasso** | Select groups and individual coordinates. |
| **Decision tree** | Retain split variables. |
| **Random forest** | Aggregate importance across trees. |
| **Gradient boosting** | Accumulate gains from successive corrections. |

## 6. Experiment

Fit a standardized lasso path on training data and compare the number of nonzero coefficients across penalties.

<details>
<summary>Worked solution</summary>

Large penalties should eventually give an intercept-only predictor.

</details>

## 7. Problem set

1. Does ridge set weak coefficients exactly to zero?
2. Why distrust impurity importance alone?
3. Fit a standardized lasso path on training data and compare the number of nonzero coefficients across penalties.

[Open the problem set](../notebooks/24_embedded_selection.ipynb) · [Wrapper Methods](../notes/23_wrapper_selection.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Linear](https://scikit-learn.org/stable/modules/linear_model.html) · [Selection](https://scikit-learn.org/stable/modules/feature_selection.html)

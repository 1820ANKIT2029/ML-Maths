# 12.10a · Standard Cross-Validation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/30_standard_cv.md) · [Lecture](../lectures/30_standard_cv.md) · [Notebook](../notebooks/30_standard_cv.ipynb)

**Syllabus coverage.** Standard CV (7)

## 1. How can every observation contribute to validation without fitting on its own label?

Cross-validation rotates the assessment subset. Each prediction comes from a model trained on other rows. It estimates performance of a learning procedure trained on a fraction of the available sample.

![Standard Cross-Validation · Each row is orange once. Three independent model fits are required, but their training sets overlap.](../diagrams/30_standard_cv.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $M$ | K by n validation membership |
| $d$ | fold counts |
| $\ell_i$ | loss of held-out prediction for i |
| $r$ | fold losses |

$$
d=M\mathbf1,\quad r=\operatorname{diag}(d)^{-1}M\ell,\qquad R_{\rm pooled}=d^\top r/n\tag{1}
$$

For nonoverlapping exhaustive folds each column of M sums to one. Pooling averages each row once. An unweighted fold average instead gives equal importance to each split. With equal fold sizes the two coincide.

$$
\hat y_i=f_{-k(i)}(x_i),\qquad R_{\rm pooled}=\frac1n\sum_i L(y_i,\hat y_i)\tag{2}
$$

The subscript excludes the containing fold. This identity assumes an additive row loss. A pooled AUC is different from averaging fold AUCs because it compares scores from different fits.

## 3. A worked example

Multiply **Fold averages** by **Row losses**. Predict the shape of **Fold losses** and compute its top-left entry.

![Fold averages times Row losses gives Fold losses](../diagrams/matrix/30_standard_cv.svg)

$$
\begin{bmatrix}1/2&1/2&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\2\\4\end{bmatrix}=\begin{bmatrix}1\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(0) + (1/2)(2) + (0)(4)=1$. The fold means are one and four. Equal-fold averaging gives 2.5 and pooling gives two.

### How often is a row used for training?

With disjoint exhaustive validation folds a row is excluded once.

$$
\sum_{k=1}^K(1-M_{ki})=K-1\tag{4}
$$

With five folds each row trains four models and validates one.

## 4. Why refit after CV?

Each evaluated model omitted a subset. Fit the selected recipe on all development observations before the single final test.

### When does leave-one-out fail for AUC?

A single validation example cannot contain both classes, so per-fold AUC is undefined.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| K folds | training fraction | smaller fitting sets | more fits and cost |

**Strength.** Reuses limited observations.

**Assumptions and limitations.** Overlapping training samples create correlated fold scores.

**Time and space.** For fitting cost F on each training subset, work is about $KF$ plus prediction. Out-of-fold predictions require $O(n)$ scalar storage.

| Method or check | How to use it |
|---|---|
| **K-fold** | Rotate disjoint folds. |
| **Shuffled K-fold** | Randomize exchangeable row order. |
| **Stratified K-fold** | Maintain approximate label balance. |
| **Repeated K-fold** | Repeat independent allocations. |
| **Repeated stratified** | Repeat with class control. |
| **Leave-one-out** | Hold one example per fit. |
| **Leave-p-out** | Enumerate held-out subsets of size p. |

## 6. Experiment

Generate out-of-fold probabilities and reproduce pooled log loss from weighted fold means.

<details>
<summary>Worked solution</summary>

Check every development record is assigned exactly once.

</details>

## 7. Problem set

1. Why refit after CV?
2. When does leave-one-out fail for AUC?
3. Generate out-of-fold probabilities and reproduce pooled log loss from weighted fold means.

[Open the problem set](../notebooks/30_standard_cv.ipynb) · [Train, Validation and Test Splits](../notes/26_basic_splits.md) · [Specialized Cross-Validation](../notes/31_specialized_cv.md) · [Cross-Validation Best Practices](../notes/32_cv_practice.md)

Further reading · [CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [Splits](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html)

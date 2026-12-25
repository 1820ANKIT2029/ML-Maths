# 12.12b · Fair Comparisons Between Pipelines

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/40_model_comparison.md) · [Lecture](../lectures/40_model_comparison.md) · [Notebook](../notebooks/40_model_comparison.ipynb)

**Syllabus coverage.** Comparison Methods (9)

## 1. How can we separate improvements in a pipeline from luck in the split?

Use the same examples, grouping rules and search budgets for each candidate. Compare the complete training procedure, including every transformation and tuning decision.

![Fair Comparisons Between Pipelines · Within each pair the orange validation cases are identical. Dark test cases stay untouched throughout development.](../diagrams/40_model_comparison.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $L$ | K by m loss matrix for K splits and m methods |
| $w$ | nonnegative length K vector of split weights summing to one |
| $e_a,e_b$ | unit vectors selecting candidate columns a and b |
| $d$ | paired loss differences |

$$
d=L(e_a-e_b),\qquad \Delta=w^\top d\tag{1}
$$

A negative contrast favors A. Pairing removes the common part of a difficult split. For two random scores A and B on the same split, expand the centered square to see the effect.

$$
\operatorname{Var}(A-B)=\operatorname{Var}(A)+\operatorname{Var}(B)-2\operatorname{Cov}(A,B)\tag{2}
$$

Positive covariance reduces variance of a paired difference. This identity does not make overlapping folds independent. Use nested evaluation if the comparison includes selection and no untouched test is available.

## 3. A worked example

Multiply **Fold losses** by **A minus B**. Predict the shape of **Paired gaps** and compute its top-left entry.

![Fold losses times A minus B gives Paired gaps](../diagrams/matrix/40_model_comparison.svg)

$$
\begin{bmatrix}3/10&2/5\\7/10&4/5\\1/2&2/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}-1/10\\-1/10\\1/10\end{bmatrix}\tag{3}
$$

The first entry is $(3/10)(1) + (2/5)(-1)=-1/10$. The gaps are $-0.1,-0.1,0.1$. Equal weighting favors A by about 0.033 loss units. The third fold still warrants inspection.

### Why is the smallest validation loss optimistic?

For fixed candidates, the minimum observed loss is at most each individual estimate. Take expectations, then minimize on the right.

$$
\mathbb E[\min_j\widehat R_j]\le\min_j\mathbb E[\widehat R_j]\tag{4}
$$

Even unbiased estimates of individual risks can give a downward-biased winning score.

## 4. Why compare with a naive predictor?

It reveals how much is gained over a rule using only training prevalence or a training mean.

### Should the outer winner be chosen separately on each outer validation set?

No. Choose using the inner data. Outer scores should evaluate the frozen inner decision.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Repeat count | sensitivity to allocations | unstable ranking | excess compute on the same cases |

**Strength.** Reusing splits exposes small consistent differences.

**Assumptions and limitations.** Repeated partitioning cannot supply new independent populations.

**Time and space.** K splits and m methods require $Km$ outer fits plus inner searches and $O(Km)$ score storage.

| Method or check | How to use it |
|---|---|
| **Naive baseline** | Quantify lift over a training-only constant. |
| **Common holdout** | Evaluate once on the same validation rows. |
| **Paired K-fold** | Align each fold across methods. |
| **Repeated CV** | Study dependence on random partitioning. |
| **Nested CV** | Evaluate a tuning policy on outer splits. |
| **Group holdout** | Assess transfer to new entities. |
| **Rolling origin** | Evaluate future periods with realistic cutoffs. |
| **Ablation** | Remove one component while controlling the rest. |
| **Multi-dataset ranks** | Compare relative standing across independent tasks. |

## 6. Experiment

Compare a prevalence baseline and two logistic pipelines on identical folds.

<details>
<summary>Worked solution</summary>

Compute signed gaps before averaging. Refit the development winner once for the final test.

</details>

## 7. Problem set

1. Why compare with a naive predictor?
2. Should the outer winner be chosen separately on each outer validation set?
3. Compare a prevalence baseline and two logistic pipelines on identical folds.

[Open the problem set](../notebooks/40_model_comparison.ipynb) · [Cross-Validation Best Practices](../notes/32_cv_practice.md) · [Statistical Tests for Model Comparison](../notes/38_paired_tests.md) · [Automated Pipeline Selection](../notes/41_automl.md)

Further reading · [CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [Nested](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) · [Comparison](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)

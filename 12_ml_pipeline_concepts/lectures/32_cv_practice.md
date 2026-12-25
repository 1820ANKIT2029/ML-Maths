# 12.10c · Cross-Validation Best Practices

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/32_cv_practice.md) · [Lecture](../lectures/32_cv_practice.md) · [Notebook](../notebooks/32_cv_practice.ipynb)

**Syllabus coverage.** CV Best Practices (6)

## 1. How do we make a small performance difference interpretable?

Evaluate both candidates on identical splits, use the same scoring convention and retain individual losses. Comparing a pair within each split removes part of the variation due to the difficulty of the held-out observations.

![Cross-Validation Best Practices · Both models struggle on fold four. Within-fold differences are more informative than comparing two unpaired sets of numbers.](../diagrams/32_cv_practice.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $L$ | K by two loss table |
| $c$ | contrast column |
| $d$ | paired differences |
| $K$ | split count |
| $\bar d$ | mean contrast |

$$
c=[1,-1]^\top,\quad d=Lc,\quad \bar d=\mathbf1^\top d/K\tag{1}
$$

A positive contrast favors the second model because lower loss is preferred. Subtracting paired losses retains their covariance. Expand the variance of the difference to see why shared folds help.

$$
\operatorname{Var}(d)=\operatorname{Var}(L_A)+\operatorname{Var}(L_B)-2\operatorname{Cov}(L_A,L_B)\tag{2}
$$

Positive covariance reduces variation of each difference. Dependence across folds remains. Use independent datasets or a justified resampling design for formal inference. Keep tuning separate from reported evaluation.

## 3. A worked example

Multiply **Paired losses** by **Contrast**. Predict the shape of **Differences** and compute its top-left entry.

![Paired losses times Contrast gives Differences](../diagrams/matrix/32_cv_practice.svg)

$$
\begin{bmatrix}3&2\\4&4\\2&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}1\\0\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(3)(1) + (2)(-1)=1$. The differences are one, zero and minus one. Equal averages conceal disagreement about which partition is hard.

### How does correlation change the effective comparison noise?

Suppose two fold losses each have variance four and correlation 0.75.

$$
\operatorname{Var}(L_A-L_B)=4+4-2(0.75)(4)=2\tag{4}
$$

Independent evaluation would give variance eight under the same marginal variances.

## 4. Should standard deviation across folds be called a confidence interval?

No. It describes fold variability. It does not directly quantify sampling uncertainty of the procedure.

### Why save actual row IDs instead of only a random seed?

Input order and software behavior can change. A versioned manifest makes the original allocation recoverable.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Repeat count | sensitivity to allocation | unstable summaries | extra compute |

**Strength.** Shared splits make differences auditable.

**Assumptions and limitations.** Repeated splits cannot create new independent observations.

**Time and space.** Two methods over R repeats of K folds require $2RK$ fits and $O(RK)$ score storage.

| Method or check | How to use it |
|---|---|
| **Split manifest** | Record stable row IDs and seed. |
| **Fold-local fitting** | Include every learned transform. |
| **Metric direction** | Convert negative scorer outputs explicitly. |
| **Paired design** | Reuse folds across candidates. |
| **Uncertainty** | Report split variation and dependence assumptions. |
| **Final audit** | Refit once and preserve the untouched test. |

## 6. Experiment

Evaluate two ridge penalties on a materialized list of splits. Verify the difference of means equals the mean difference.

<details>
<summary>Worked solution</summary>

Inspect fold reversals before drawing conclusions.

</details>

## 7. Problem set

1. Should standard deviation across folds be called a confidence interval?
2. Why save actual row IDs instead of only a random seed?
3. Evaluate two ridge penalties on a materialized list of splits. Verify the difference of means equals the mean difference.

[Open the problem set](../notebooks/32_cv_practice.ipynb) · [Standard Cross-Validation](../notes/30_standard_cv.md) · [Statistical Tests for Model Comparison](../notes/38_paired_tests.md) · [Fair Comparisons Between Pipelines](../notes/40_model_comparison.md)

Further reading · [CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [Comparison](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)

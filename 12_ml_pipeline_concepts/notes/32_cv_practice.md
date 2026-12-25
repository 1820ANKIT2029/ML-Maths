# 12.10c · Cross-Validation Best Practices

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/32_cv_practice.md) · [Lecture](../lectures/32_cv_practice.md) · [Notebook](../notebooks/32_cv_practice.ipynb)

### 1. The Big Picture (What & Why)

**How do we make a small performance difference interpretable?**

Evaluate both candidates on identical splits, use the same scoring convention and retain individual losses. Comparing a pair within each split removes part of the variation due to the difficulty of the held-out observations.

### 2. How It Works (Intuition & Algorithm)

~~~text
Freeze the split manifest and metric
      |
      v
Fit both complete pipelines on every training partition
      |
      v
Inspect paired differences, uncertainty and failure cases
~~~

| Method or check | How to use it |
|---|---|
| **Split manifest** | Record stable row IDs and seed. |
| **Fold-local fitting** | Include every learned transform. |
| **Metric direction** | Convert negative scorer outputs explicitly. |
| **Paired design** | Reuse folds across candidates. |
| **Uncertainty** | Report split variation and dependence assumptions. |
| **Final audit** | Refit once and preserve the untouched test. |

### 3. Visual / Diagram

![Cross-Validation Best Practices · Both models struggle on fold four. Within-fold differences are more informative than comparing two unpaired sets of numbers.](../diagrams/32_cv_practice.svg)

Both models struggle on fold four. Within-fold differences are more informative than comparing two unpaired sets of numbers.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Paired losses** by **Contrast**. Predict the shape of **Differences** and compute its top-left entry.

![Paired losses times Contrast gives Differences](../diagrams/matrix/32_cv_practice.svg)

$$
\begin{bmatrix}3&2\\4&4\\2&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}1\\0\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(3)(1) + (2)(-1)=1$. The differences are one, zero and minus one. Equal averages conceal disagreement about which partition is hard.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Repeat count | sensitivity to allocation | unstable summaries | extra compute |

**Strength.** Shared splits make differences auditable.

**Assumptions and limitations.** Repeated splits cannot create new independent observations.

**Time and space.** Two methods over R repeats of K folds require $2RK$ fits and $O(RK)$ score storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Evaluate two ridge penalties on a materialized list of splits. Verify the difference of means equals the mean difference.

**Sanity check.** Inspect fold reversals before drawing conclusions.

[Open the problem set](../notebooks/32_cv_practice.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Should standard deviation across folds be called a confidence interval?**

<details>
<summary>Worked solution</summary>

No. It describes fold variability. It does not directly quantify sampling uncertainty of the procedure.

</details>

**Related topics.** [Standard Cross-Validation](../notes/30_standard_cv.md) · [Statistical Tests for Model Comparison](../notes/38_paired_tests.md) · [Fair Comparisons Between Pipelines](../notes/40_model_comparison.md)

Further reading · [CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [Comparison](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)

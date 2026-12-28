# 12.9a · Train, Validation and Test Splits

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/26_basic_splits.md) · [Lecture](../lectures/26_basic_splits.md) · [Notebook](../notebooks/26_basic_splits.ipynb)

**Syllabus coverage.** Basic Splits (5)

## 1. Which observations should decide the model and which should measure it?

A holdout separates learning from evaluation. Training sets estimate parameters, validation sets guide choices and a final untouched set estimates performance after those choices. Define the unit of independence before allocating rows.

![Train, Validation and Test Splits · After model selection the original validation examples can join training. The test labels never guide choices.](../diagrams/26_basic_splits.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d data |
| $S_T,S_V,S_E$ | row selectors for training validation and test |
| $\ell$ | loss column |
| $f$ | frozen predictor |
| $m$ | test size |

$$
X_T=S_TX,\qquad S_TS_E^\top=0,\qquad S_T^\top S_T+S_V^\top S_V+S_E^\top S_E=I\tag{1}
$$

Each selector contains distinct standard basis rows. The first identity with zero checks disjointness. The sum checks exact coverage. Under independent sampling from the deployment distribution, the test mean estimates the fixed predictor's risk.

$$
\hat R_E=\mathbf1^\top S_E\ell/m,\qquad \operatorname{Var}(\hat R_E\mid f)=\sigma_\ell^2/m\tag{2}
$$

Here $\sigma_\ell^2$ is per-example loss variance. Repeated test-driven tuning invalidates the fixed-model interpretation.

## 3. A worked example

Multiply **Test selector** by **Losses**. Predict the shape of **Test losses** and compute its top-left entry.

![Test selector times Losses gives Test losses](../diagrams/matrix/26_basic_splits.svg)

$$
\begin{bmatrix}0&1&0&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\1\\1\end{bmatrix}=\begin{bmatrix}0\\1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(0) + (0)(1) + (0)(1)=0$. The selected losses are zero and one. Test error is one half. Such a small sample gives a very noisy estimate.

### How many independent test cases give a worst-case standard error of 0.025 for accuracy?

Bernoulli variance is at most one quarter.

$$
\sqrt{0.25/m}\le0.025\Rightarrow m\ge400\tag{4}
$$

This controls a standard error under independent sampling, not a confidence interval half-width.

## 4. Why stratify?

Preserve approximate class proportions when independent rows allow shuffling. Check that every class has enough examples.

### When should validation be a full cohort?

When deployment targets a new site or group, hold out entire units.

### Why the divisor is the test size

Condition on the frozen predictor. For test losses $L_i$ with finite variance, expand
$$
\operatorname{Var}(\hat R_E\mid f)=
\frac{\sum_i\operatorname{Var}(L_i\mid f)+2\sum_{i<j}\operatorname{Cov}(L_i,L_j\mid f)}{m^2}.
$$
Independent identically distributed test cases reduce this to $\sigma_\ell^2/m$. Copying every case twice leaves the test mean unchanged, so it cannot halve its variance. The covariance terms account for that dependence. For a binary loss $p(1-p)=1/4-(p-1/2)^2$ gives the worst case.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Test fraction | precision of final estimate | unstable score | insufficient training data |

**Strength.** Simple roles are easy to audit.

**Assumptions and limitations.** Row disjointness does not guarantee independent customers or dates.

**Time and space.** Random allocation takes $O(n)$ time and index storage. Store indices instead of dense selectors.

| Method or check | How to use it |
|---|---|
| **Random holdout** | Shuffle exchangeable observations. |
| **Stratified holdout** | Preserve approximate class ratios. |
| **Three-way** | Separate tuning and final evaluation. |
| **Predefined** | Preserve a published benchmark split. |
| **External cohort** | Reserve an independent source. |

## 6. Experiment

Create a reproducible stratified three-way partition and verify coverage.

<details>
<summary>Worked solution</summary>

Sorted concatenated indices must match the original indices exactly.

</details>

## 7. Problem set

1. Why stratify?
2. When should validation be a full cohort?
3. Create a reproducible stratified three-way partition and verify coverage.

[Open the problem set](../notebooks/26_basic_splits.ipynb) · [Time-Aware Splits](../notes/27_time_splits.md) · [Group-Aware Splits](../notes/28_group_splits.md) · [Standard Cross-Validation](../notes/30_standard_cv.md)

Further reading · [CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [Splits](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html)

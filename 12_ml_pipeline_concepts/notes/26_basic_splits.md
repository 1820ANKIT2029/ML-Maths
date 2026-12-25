# 12.9a · Train, Validation and Test Splits

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/26_basic_splits.md) · [Lecture](../lectures/26_basic_splits.md) · [Notebook](../notebooks/26_basic_splits.ipynb)

### 1. The Big Picture (What & Why)

**Which observations should decide the model and which should measure it?**

A holdout separates learning from evaluation. Training sets estimate parameters, validation sets guide choices and a final untouched set estimates performance after those choices. Define the unit of independence before allocating rows.

### 2. How It Works (Intuition & Algorithm)

~~~text
Specify the population and unit
      |
      v
Assign disjoint partitions
      |
      v
Tune on validation and test the frozen choice once
~~~

| Method or check | How to use it |
|---|---|
| **Random holdout** | Shuffle exchangeable observations. |
| **Stratified holdout** | Preserve approximate class ratios. |
| **Three-way** | Separate tuning and final evaluation. |
| **Predefined** | Preserve a published benchmark split. |
| **External cohort** | Reserve an independent source. |

### 3. Visual / Diagram

![Train, Validation and Test Splits · After model selection the original validation examples can join training. The test labels never guide choices.](../diagrams/26_basic_splits.svg)

After model selection the original validation examples can join training. The test labels never guide choices.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Test selector** by **Losses**. Predict the shape of **Test losses** and compute its top-left entry.

![Test selector times Losses gives Test losses](../diagrams/matrix/26_basic_splits.svg)

$$
\begin{bmatrix}0&1&0&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\1\\1\end{bmatrix}=\begin{bmatrix}0\\1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(0) + (0)(1) + (0)(1)=0$. The selected losses are zero and one. Test error is one half. Such a small sample gives a very noisy estimate.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Test fraction | precision of final estimate | unstable score | insufficient training data |

**Strength.** Simple roles are easy to audit.

**Assumptions and limitations.** Row disjointness does not guarantee independent customers or dates.

**Time and space.** Random allocation takes $O(n)$ time and index storage. Store indices instead of dense selectors.

### 6. Practical Checks & Companion Notebook

**Experiment.** Create a reproducible stratified three-way partition and verify coverage.

**Sanity check.** Sorted concatenated indices must match the original indices exactly.

[Open the problem set](../notebooks/26_basic_splits.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why stratify?**

<details>
<summary>Worked solution</summary>

Preserve approximate class proportions when independent rows allow shuffling. Check that every class has enough examples.

</details>

**Related topics.** [Time-Aware Splits](../notes/27_time_splits.md) · [Group-Aware Splits](../notes/28_group_splits.md) · [Standard Cross-Validation](../notes/30_standard_cv.md)

Further reading · [CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [Splits](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html)

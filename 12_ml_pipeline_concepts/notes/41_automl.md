# 12.12c · Automated Pipeline Selection

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/41_automl.md) · [Lecture](../lectures/41_automl.md) · [Notebook](../notebooks/41_automl.ipynb)

### 1. The Big Picture (What & Why)

**What exactly is automated when software chooses a model for us?**

Automated machine learning searches over recipes for preparing data, selecting a model family and setting its controls. You still specify what counts as success and which examples the learner may see.

### 2. How It Works (Intuition & Algorithm)

~~~text
Define legal recipes and a resource budget
      |
      v
Fit each complete recipe inside shared development splits
      |
      v
Refit the chosen pipeline and audit on the untouched test
~~~

| Method or check | How to use it |
|---|---|
| **Conditional grid** | Specify legal family-specific parameter sets. |
| **Random portfolios** | Sample from several families. |
| **Bayesian search** | Model loss as a function of settings. |
| **Evolutionary pipelines** | Mutate and recombine recipes as in TPOT. |
| **Meta-learning** | Seed a search from related tasks. |
| **Multi-fidelity allocation** | Escalate promising trials to higher resources. |
| **Ensemble selection** | Combine models using out-of-fold evidence. |
| **Stacking** | Train a second level on cross-fitted predictions. |
| **Budget-aware search** | Include evaluation cost when proposing candidates. |

### 3. Visual / Diagram

![Automated Pipeline Selection · A linear branch can tune a penalty after scaling. A tree branch can skip scaling and tune leaf size instead.](../diagrams/41_automl.svg)

A linear branch can tune a penalty after scaling. A tree branch can skip scaling and tune leaf size instead.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $a$ | recipe structure |
| $\lambda\in\Lambda_a$ | settings legal for that recipe |
| $T_k,V_k$ | training and validation indices for fold k |
| $f_{a,\lambda}^{T_k}$ | pipeline fitted on the training partition |
| $L$ | fold by candidate matrix of mean losses |

$$
L_{kj}=\frac{1}{|V_k|}\sum_{i\in V_k}\ell(y_i,f_{a_j,\lambda_j}^{T_k}(x_i))\tag{1}
$$

The loss function $\ell$ scores a validation target against its prediction. A candidate j is a complete pair of structure and settings. The search may visit only a subset J within the compute budget.

$$
\hat j=\arg\min_{j\in J}(L^\top w)_j,\qquad \hat f=f_{a_{\hat j},\lambda_{\hat j}}^{D}\tag{2}
$$

The fold weights w sum to one and D contains all development rows. Refit after selection. A test set used to extend the search has become another validation set.

#### Worked example

Multiply **Candidate by fold loss** by **Equal weights**. Predict the shape of **Mean losses** and compute its top-left entry.

![Candidate by fold loss times Equal weights gives Mean losses](../diagrams/matrix/41_automl.svg)

$$
\begin{bmatrix}3/10&1/2\\2/5&3/10\\1/5&3/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}2/5\\7/20\\2/5\end{bmatrix}\tag{3}
$$

The first entry is $(3/10)(1/2) + (1/2)(1/2)=2/5$. The second recipe wins at 0.35. The best single fold belongs to the third recipe, which averages 0.4.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Search budget | number and fidelity of fits | misses strong families | increases selection bias and cost |

**Strength.** Tests interactions between preprocessing and modeling.

**Assumptions and limitations.** An invalid split contaminates every trial.

**Time and space.** For J visited recipes and K folds the fit count is $K\lvert J\rvert+1$ with refit. Retain the score matrix and final model.

### 6. Practical Checks & Companion Notebook

**Experiment.** Search two conditional branches with fold-local transformations and inspect the selected recipe.

**Sanity check.** Confirm the search evaluates five legal candidates and the held-out evaluation uses the refitted pipeline.

[Open the problem set](../notebooks/41_automl.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why use conditional settings?**

<details>
<summary>Worked solution</summary>

Tree depth is meaningless for a linear classifier. Conditional spaces remove invalid combinations and wasted evaluations.

</details>

**Related topics.** [Automated Feature Engineering](../notes/21_automated_features.md) · [Fair Comparisons Between Pipelines](../notes/40_model_comparison.md) · [Hyperparameter Search Strategies](../notes/42_search_strategies.md)

Further reading · [AutoML](https://automl.github.io/auto-sklearn/master/) · [Pipeline](https://scikit-learn.org/stable/modules/compose.html) · [Nested](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

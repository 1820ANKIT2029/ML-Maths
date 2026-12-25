# 12.13c · Tuning Frameworks and Trial Records

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/44_tuning_frameworks.md) · [Lecture](../lectures/44_tuning_frameworks.md) · [Notebook](../notebooks/44_tuning_frameworks.ipynb)

**Syllabus coverage.** Tuning Frameworks (10)

## 1. Why can two tuning tools select different winners from identical trial records?

A trial couples settings to data splits, resources and an objective. Confusing a loss to minimize with a score to maximize can reverse the entire ranking. Preserve enough information to reconstruct every decision.

![Tuning Frameworks and Trial Records · A searcher proposes settings. A scheduler controls resources. A trial record should identify exactly what was evaluated.](../diagrams/44_tuning_frameworks.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $S$ | m by K matrix of negative losses for m complete trials |
| $w$ | K-vector of fold weights summing to one |
| $r$ | mean positive losses |
| $J$ | set of comparable successful trials |

$$
r=-Sw,\qquad j^*=\arg\min_{j\in J}r_j=\arg\max_{j\in J}(Sw)_j\tag{1}
$$

Some evaluation tools maximize every score, so loss-based scorers negate the loss. Undo that sign once when reporting. A trial stopped at low budget may lack a comparable full-budget score.

$$
w_k=\frac{n_k}{\sum_l n_l},\qquad r_j=\frac{\sum_k n_k L_{jk}}{\sum_k n_k}\tag{2}
$$

Here $n_k$ is the validation count and $L_{jk}=-S_{jk}$ is the fold mean loss. Size weighting pools additive row losses. Many tools use equal fold weights by default.

## 3. A worked example

Multiply **Negative losses** by **Equal weights**. Predict the shape of **Mean scores** and compute its top-left entry.

![Negative losses times Equal weights gives Mean scores](../diagrams/matrix/44_tuning_frameworks.svg)

$$
\begin{bmatrix}-1/5&-3/5\\-3/10&-2/5\\-7/10&-1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}-2/5\\-7/20\\-9/20\end{bmatrix}\tag{3}
$$

The first entry is $(-1/5)(1/2) + (-3/5)(1/2)=-2/5$. The largest score is $-0.35$ in row two. The corresponding positive loss is 0.35. Minimizing the raw scores would choose the worst row.

### Can a monotone transform change a winner?

Strictly increasing transforms preserve ranks when applied after aggregation. A nonlinear transformation before averaging changes the objective.

$$
\sqrt{\sum_k w_k L_k}\ge\sum_k w_k\sqrt{L_k}\tag{4}
$$

Concavity of the square root explains why root mean squared error after pooling differs from averaging fold RMSE.

## 4. Should a failed fit receive a loss of zero?

No. That can make failure look optimal. Record the exception, diagnose it and explicitly exclude invalid trials.

### What metadata matters beyond a seed?

Keep split identifiers, data and library versions, search space, objective direction, resource limits and fit status.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Parallel workers | concurrent trials | unused capacity | resource contention |

**Strength.** Trial records support reproducible comparisons.

**Assumptions and limitations.** Concurrent proposals can depend on completion order, even with fixed random seeds.

**Time and space.** Storing and aggregating m trials over K folds takes $O(mK)$ space and time beyond fitting. Refit one final pipeline.

| Method or check | How to use it |
|---|---|
| **Scikit-learn** | Use a pipeline with grid or randomized search. |
| **Optuna** | Separate objectives, samplers and pruners. |
| **Ray Tune** | Schedule distributed trials under resource limits. |
| **Hyperopt** | Describe conditional search spaces. |
| **KerasTuner** | Tune model-building choices. |
| **SMAC** | Optimize algorithm configurations with a surrogate. |
| **Ax** | Manage sequential experiments and objectives. |
| **Weights & Biases Sweeps** | Track and coordinate parameter sweeps. |
| **FLAML** | Explore learners under a cost budget. |
| **Nevergrad** | Compare derivative-free optimization strategies. |

## 6. Experiment

Reconstruct a search result from its per-split logs. Compare the recovered winner with the framework selection.

<details>
<summary>Worked solution</summary>

The largest negative log-loss score must match the smallest mean positive loss.

</details>

## 7. Problem set

1. Should a failed fit receive a loss of zero?
2. What metadata matters beyond a seed?
3. Reconstruct a search result from its per-split logs. Compare the recovered winner with the framework selection.

[Open the problem set](../notebooks/44_tuning_frameworks.ipynb) · [Fair Comparisons Between Pipelines](../notes/40_model_comparison.md) · [Hyperparameter Search Strategies](../notes/42_search_strategies.md) · [Early Stopping and Trial Pruning](../notes/45_early_stopping.md)

Further reading · [Search](https://scikit-learn.org/stable/modules/grid_search.html) · [Optuna](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html) · [Ray](https://docs.ray.io/en/latest/tune/index.html)

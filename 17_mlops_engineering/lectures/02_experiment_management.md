# 17.2 · Experiment Management

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_experiment_management.md) · [Lecture](../lectures/02_experiment_management.md) · [Notebook](../notebooks/02_experiment_management.ipynb)

## 1. How do we know whether a new model improved or simply received an easier evaluation?

Experiment management records what changed between runs. A paired comparison evaluates two recipes on identical partitions, so each difference refers to the same examples. The run record must preserve enough information to reconstruct those partitions and fits.

1. Freeze the metric, dataset snapshot and partition identifiers.
2. Run each complete training recipe on identical folds and record artifacts and parameters.
3. Inspect paired differences, select a recipe and refit on development data.

~~~text
Snapshot + split manifest
     |               |
 baseline run    candidate run
     +------ paired losses ------> decision
~~~

![The candidate wins on two folds but loses on the middle fold. Averages depend on how much each fold represents.](../diagrams/02_experiment_management.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $L$ | K folds by m recipes matrix of validation losses |
| $w$ | K-vector of nonnegative fold weights summing to one |
| $e_a,e_b$ | unit vectors selecting the baseline and candidate |
| $d$ | candidate loss minus baseline loss by fold |

Fit each pipeline anew on the complement of its validation fold. For additive losses, let $n_k$ denote fold size and $\ell_{ij}$ the held-out loss of case i for recipe j.

$$
L_{kj}=\frac1{n_k}\sum_{i\in V_k}\ell_{ij},\quad r=L^\top w,\quad d=L(e_b-e_a)\tag{1}
$$

The vector r contains one overall loss per recipe. Pairing before averaging gives the same signed difference as subtracting the aggregate scores.

$$
\Delta=w^\top d=r_b-r_a,\qquad w_k=\frac{n_k}{\sum_l n_l}\tag{2}
$$

Size weights estimate mean loss per validation appearance. Equal weights instead treat each fold as a unit. Lower loss is better.

## 3. A worked example

Multiply **Fold losses** by **Candidate minus base**. What shape should **Paired changes** have? Calculate its first entry before continuing.

![Fold losses times Candidate minus base gives Paired changes](../diagrams/matrix/02_experiment_management.svg)

$$
\begin{bmatrix}0.2&0.15\\0.4&0.5\\0.3&0.2\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\1\end{bmatrix}=\begin{bmatrix}-0.05\\0.1\\-0.1\end{bmatrix}\tag{3}
$$

The first entry is $(0.2)(-1) + (0.15)(1)=-0.05$. Equal-fold averaging gives an improvement of about 0.0167. With weights 0.1, 0.8 and 0.1 the gap is positive 0.065, favoring the baseline.

#### Why can pairing help?

For random scores A and B on the same evaluation sample, expand the variance of their difference.

$$
\operatorname{Var}(B-A)=\operatorname{Var}(B)+\operatorname{Var}(A)-2\operatorname{Cov}(A,B)\tag{4}
$$

Shared difficult cases can give positive covariance. Overlapping training folds still correlate fold scores. Treating folds as independent replicates can understate uncertainty.

## 4. Extending the model

### Why separate tuning from assessment?

For trial losses estimated from validation data, the minimum estimate is no larger than the estimate for any fixed candidate. Taking expectations gives

$$
\mathbb E[\min_j\hat R_j]\le\min_j\mathbb E[\hat R_j]\tag{5}
$$

Searching many alternatives can therefore lower the reported winning score even when each estimate is individually unbiased. A held-out test or nested evaluation measures the selected procedure more honestly.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Number of folds | validation allocation | less training data per fit | many expensive fits |
| Trial budget | search coverage | missed alternatives | selection optimism |

**Strengths**

- Controls differences in case mix.
- Makes trials auditable and repeatable.

**Limitations**

- Logging does not correct leakage.
- Frequent tuning on one split biases the winning score.

**Time and space.** K folds and m recipes require Km fits plus a final refit. Store $O(Km)$ metrics, with additional space for split indices and artifacts. Only the selected pipeline is needed for ordinary inference.

| Concept | How it works and what to check |
|---|---|
| **1. Experiment question** | Name the hypothesis and the smallest improvement worth acting on. |
| **2. Run identity** | Give each execution a unique ID and connect related trials to the same study. |
| **3. Parameters** | Log effective values including defaults and transformations. |
| **4. Code and environment** | Record the revision, dependencies, hardware settings and random seeds. |
| **5. Dataset lineage** | Link the source snapshot, split manifest and label definition. |
| **6. Metrics** | Preserve direction, units, averaging convention and per-fold outcomes. |
| **7. Artifacts** | Retain model files, evaluation tables, plots and relevant diagnostics. |
| **8. Search tracking** | Record failed and pruned trials as well as winners to expose selection effects. |
| **9. Reproduction** | Repeat a selected run from its recorded inputs and compare within a declared tolerance. |

## 6. Engineering case and experiment

Two experiments use the same regression model but different shrinkage. Inspect the loss on each fold before choosing. Save the fold indices and environment alongside the local metrics. A production tracker can persist this material beyond a notebook session.

**Lab.** Log two ridge pipelines in a local experiment table, recover the winner from fold records and evaluate once.

**Check.** The weighted average of paired gaps must equal the difference of weighted averages.

## 7. Problems for review

**1. Can we pool fold RMSE values by size to recover pooled RMSE?**

<details>
<summary>Worked solution</summary>

Pool squared errors first and take a single square root.

</details>

**2. When should trials use different seeds?**

<details>
<summary>Worked solution</summary>

Use matched seed sets across recipes to study sensitivity to randomness.

</details>

**3. What if one trial failed on a difficult fold?**

<details>
<summary>Worked solution</summary>

Record the failure and diagnose it. Do not compare averages on unequal surviving folds.

</details>

[Open the problem set](../notebooks/02_experiment_management.ipynb) · [MLOps Foundations](../notes/01_mlops_foundations.md) · [Training Infrastructure](../notes/05_training_infrastructure.md) · [Model Registry and Governance](../notes/06_registry_governance.md)

Further reading · [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/) · [Nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

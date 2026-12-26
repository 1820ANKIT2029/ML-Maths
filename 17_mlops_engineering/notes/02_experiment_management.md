# 17.2 · Experiment Management

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_experiment_management.md) · [Lecture](../lectures/02_experiment_management.md) · [Notebook](../notebooks/02_experiment_management.ipynb)

### 1. The Big Picture (What & Why)

**How do we know whether a new model improved or simply received an easier evaluation?**

Experiment management records what changed between runs. A paired comparison evaluates two recipes on identical partitions, so each difference refers to the same examples. The run record must preserve enough information to reconstruct those partitions and fits.

**Real-world analogy.** A taste test is more informative when the same judges score both recipes under the same conditions.

**Best used for.** Comparing preprocessing, model families and hyperparameters with reproducible evidence and a reserved final test.

### 2. How It Works (Intuition & Algorithm)

1. Freeze the metric, dataset snapshot and partition identifiers.
2. Run each complete training recipe on identical folds and record artifacts and parameters.
3. Inspect paired differences, select a recipe and refit on development data.

~~~text
Snapshot + split manifest
     |               |
 baseline run    candidate run
     +------ paired losses ------> decision
~~~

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

### 3. Visual / Diagram

![The candidate wins on two folds but loses on the middle fold. Averages depend on how much each fold represents.](../diagrams/02_experiment_management.svg)

The candidate wins on two folds but loses on the middle fold. Averages depend on how much each fold represents.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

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

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Log two ridge pipelines in a local experiment table, recover the winner from fold records and evaluate once.

**Sanity check.** The weighted average of paired gaps must equal the difference of weighted averages.

[Open the problem set](../notebooks/02_experiment_management.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is a seed a complete experiment record?**

<details>
<summary>Worked solution</summary>

No. Data order, split IDs, transformations, software versions and effective parameters can change even with the same seed.

</details>

**Related topics.** [MLOps Foundations](../notes/01_mlops_foundations.md) · [Training Infrastructure](../notes/05_training_infrastructure.md) · [Model Registry and Governance](../notes/06_registry_governance.md)

Further reading · [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/) · [Nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

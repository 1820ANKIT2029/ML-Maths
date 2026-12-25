# 12.10b · Specialized Cross-Validation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/31_specialized_cv.md) · [Lecture](../lectures/31_specialized_cv.md) · [Notebook](../notebooks/31_specialized_cv.ipynb)

**Syllabus coverage.** Specialized CV (9: TimeSeries, Blocked, Group, StratifiedGroup, LOGO, Nested, Adversarial, Purged, CPCV)

## 1. What if rows overlap in time, identity or the model selection process?

Specialized splits preserve the independence required by a deployment question. Nested CV measures a tuning procedure. Purging removes training examples whose label intervals overlap validation intervals. These solve different problems and can be combined.

![Specialized Cross-Validation · The two outer validation examples never enter the inner search. Refit the winning recipe on the outer training block.](../diagrams/31_specialized_cv.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $T_k,V_k$ | outer training and validation indices |
| $I_i$ | label interval for row i |
| $\lambda$ | candidate configuration |
| $J_k$ | inner loss |
| $K$ | outer fold count |

$$
\hat\lambda_k=\arg\min_\lambda J_k(\lambda;T_k),\quad \hat R=\frac1K\sum_k L_{V_k}(f_{T_k,\hat\lambda_k})\tag{1}
$$

Choose hyperparameters separately within every outer training block. For interval data form a binary conflict matrix $O_{ij}$ when the label windows overlap. Let v mark validation membership. A training mask can then be filtered using

$$
O_{ij}=\mathbf1[I_i\cap I_j\ne\varnothing],\qquad a=(\mathbf1-v)\odot\mathbf1[Ov=0]\tag{2}
$$

The product counts conflicts for every row. Intersect a with any required chronology and embargo. Purging alone can still leave future training data and therefore does not simulate a forward forecast.

## 3. A worked example

Multiply **Overlap matrix** by **Validation flag**. Predict the shape of **Conflicts** and compute its top-left entry.

![Overlap matrix times Validation flag gives Conflicts](../diagrams/matrix/31_specialized_cv.svg)

$$
\begin{bmatrix}1&1&0\\1&1&1\\0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\0\end{bmatrix}=\begin{bmatrix}1\\1\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(0) + (0)(0)=1$. Row two overlaps validation and is removed. Row three is conflict-free but may still be temporally ineligible.

### How many combinatorial holdouts exist?

Partition time into B blocks and choose h for each validation set.

$$
N=\binom Bh\tag{4}
$$

Six blocks with two held out give 15 choices. They overlap and cannot be counted as 15 independent experiments.

## 4. Why can inner and outer splitters need the same groups?

If deployment is to unseen subjects, an inner search that exploits subject overlap can favor an unsuitable configuration.

### What does high domain-classifier AUC suggest?

Inputs distinguish training from deployment rows. Check source artifacts and covariate shifts before attributing changes to model quality.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Embargo length | separation after validation | residual dependence | training data depleted |

**Strength.** Aligns validation with dependence structure.

**Assumptions and limitations.** Adversarial validation identifies input shift without directly measuring target accuracy.

**Time and space.** Nested CV with K outer folds, J inner folds and M candidates requires $K(JM+1)$ fits. Dense overlaps need $O(n^2)$ storage.

| Method or check | How to use it |
|---|---|
| **TimeSeries** | Train on earlier records. |
| **Blocked** | Hold contiguous blocks and check neighbor dependence. |
| **Group** | Separate entities. |
| **StratifiedGroup** | Balance classes subject to group constraints. |
| **LOGO** | Hold out one group. |
| **Nested** | Separate tuning from assessment. |
| **Adversarial** | Predict dataset origin to diagnose shift. |
| **Purged** | Remove intersecting label intervals. |
| **CPCV** | Combine block holdouts with purging and appropriate embargoes. |

## 6. Experiment

Nest a regularization search inside stratified outer folds and compare inner selection loss with outer assessment.

<details>
<summary>Worked solution</summary>

Only development data enter the outer loop. Inspect how the chosen regularization changes by fold.

</details>

## 7. Problem set

1. Why can inner and outer splitters need the same groups?
2. What does high domain-classifier AUC suggest?
3. Nest a regularization search inside stratified outer folds and compare inner selection loss with outer assessment.

[Open the problem set](../notebooks/31_specialized_cv.ipynb) · [Time-Aware Splits](../notes/27_time_splits.md) · [Group-Aware Splits](../notes/28_group_splits.md) · [Cross-Validation Best Practices](../notes/32_cv_practice.md)

Further reading · [Nested](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) · [CPCV](https://skfolio.org/generated/skfolio.model_selection.CombinatorialPurgedCV.html) · [Shift](https://arxiv.org/abs/1810.11953)

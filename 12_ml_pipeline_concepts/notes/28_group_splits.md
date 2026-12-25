# 12.9c · Group-Aware Splits

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/28_group_splits.md) · [Lecture](../lectures/28_group_splits.md) · [Notebook](../notebooks/28_group_splits.ipynb)

### 1. The Big Picture (What & Why)

**Does the model recognize a pattern or remember a customer?**

Repeated rows from one subject can be nearly identical. For deployment to unseen subjects, allocate complete groups together. Decide whether evaluation should weight each observation or each subject equally.

### 2. How It Works (Intuition & Algorithm)

~~~text
Define the independent grouping key
      |
      v
Assign groups to folds before fitting
      |
      v
Check overlap, support and group-level error
~~~

| Method or check | How to use it |
|---|---|
| **Group holdout** | Reserve one disjoint group subset. |
| **Group K-fold** | Validate each group once. |
| **Stratified group K-fold** | Approximate class balance without splitting groups. |
| **Leave-one-group-out** | Test one subject or site per fit. |
| **Leave-p-groups-out** | Enumerate held-out group combinations. |

### 3. Visual / Diagram

![Group-Aware Splits · The groups contain three, two and three records. Each group appears in validation exactly once.](../diagrams/28_group_splits.svg)

The groups contain three, two and three records. Each group appears in validation exactly once.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $G$ | n by g one-hot membership |
| $F$ | g by K group assignment |
| $M$ | row by fold validation indicators |
| $d$ | group counts |
| $\ell$ | per-row losses |

$$
M=GF,\quad d=G^\top\mathbf1,\quad r=\operatorname{diag}(d)^{-1}G^\top\ell\tag{1}
$$

Each row inherits its group's fold. The vector r gives mean loss for every nonempty group. Two natural populations correspond to uniformly selecting a row or uniformly selecting a group.

$$
R_{\rm row}=d^\top r/n,\qquad R_{\rm group}=\mathbf1^\top r/g\tag{2}
$$

A large group has more influence on the first metric. Choose the estimand from deployment and report support. If identities overlap across multiple keys, consider connected components of linked identities.

#### Worked example

Multiply **Membership** by **Group folds**. Predict the shape of **Row folds** and compute its top-left entry.

![Membership times Group folds gives Row folds](../diagrams/matrix/28_group_splits.svg)

$$
\begin{bmatrix}1&0\\1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1\\1&0\end{bmatrix}=\begin{bmatrix}0&1\\0&1\\1&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (0)(1)=0$. The first two records always share a fold. The last record alone belongs to the first fold.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Number of folds | training fraction per fit | unrepresentative training sizes | few groups per validation |

**Strength.** Tests transfer to unseen entities.

**Assumptions and limitations.** Some groups may contain all positive labels, making stratification impossible.

**Time and space.** A keyed assignment uses $O(n+g)$ storage. K-fold evaluation requires K refits.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare shuffled row folds to grouped folds on repeated subject identifiers.

**Sanity check.** Grouped fold overlap must be zero for every validation fold.

[Open the problem set](../notebooks/28_group_splits.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can group splitting be too pessimistic?**

<details>
<summary>Worked solution</summary>

Yes, if deployment predicts later records for known customers. A chronological split within known histories answers that question.

</details>

**Related topics.** [Duplicates and Inconsistencies](../notes/05_duplicates.md) · [Train, Validation and Test Splits](../notes/26_basic_splits.md) · [Specialized Cross-Validation](../notes/31_specialized_cv.md)

Further reading · [CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [Splits](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html)

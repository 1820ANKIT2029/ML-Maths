# 12.8b · Wrapper Methods

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/23_wrapper_selection.md) · [Lecture](../lectures/23_wrapper_selection.md) · [Notebook](../notebooks/23_wrapper_selection.ipynb)

**Syllabus coverage.** Wrapper Methods (10)

## 1. Is the best feature on its own the best addition to a model?

A wrapper evaluates a subset by actually fitting the intended learner. Like choosing a second teammate, the value depends on what is already present. Search can become costly and can overfit validation folds.

![Wrapper Methods · Forward search commits to one branch at the first step. A better pair may require discarding the initial winner.](../diagrams/23_wrapper_selection.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $S$ | subset of input indices |
| $P_S$ | coordinate selection matrix |
| $K$ | inner fold count |
| $V_k$ | validation indices |
| $f_{S,k}$ | learner trained on the corresponding complement |

$$
X_S=XP_S,\qquad J(S)=\frac1K\sum_k\frac1{|V_k|}\sum_{i\in V_k}\ell(y_i,f_{S,k}(x_{i,S}))\tag{1}
$$

Here loss $\ell$ is measured on unseen inner-fold rows. A forward step chooses the remaining column producing the smallest loss after it joins the existing set. Stop by a predefined budget or tolerance.

$$
j^*=\arg\min_{j\notin S}J(S\cup\{j\}),\qquad S\leftarrow S\cup\{j^*\}\tag{2}
$$

The same validation scores drive many comparisons. An outer split measures generalization of this adaptive process. Refit scaling inside every candidate fit.

## 3. A worked example

Multiply **Full features** by **Column map**. Predict the shape of **Chosen order** and compute its top-left entry.

![Full features times Column map gives Chosen order](../diagrams/matrix/23_wrapper_selection.svg)

$$
\begin{bmatrix}1&4&2\\2&3&5\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1\\0&0\\1&0\end{bmatrix}=\begin{bmatrix}2&1\\5&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (4)(0) + (2)(1)=2$. The third feature becomes the first output. Keep that order when passing serving rows to the fitted estimator.

### How many evaluations does forward selection save?

Take d equal to 20 and select three. Compare forward steps with exhaustive triples.

$$
20+19+18=57,\qquad \binom{20}{3}=1140\tag{4}
$$

With four folds the fit counts become 228 and 4560. The cheaper procedure explores only a fraction of the space.

## 4. Why can backward search fail in wide data?

The full starting model may be ill-conditioned or too expensive to fit even once.

### Can the best subset change with the estimator?

Yes. A linear estimator and a tree can exploit different interactions.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Subset budget | allowed features | missed signal | selection noise |

**Strength.** Learner-specific interactions can influence selection.

**Assumptions and limitations.** Greedy steps can miss joint effects.

**Time and space.** Selecting k from d uses $K[kd-k(k-1)/2]$ forward fits, plus refitting. Sequential search stores one current model and candidate scores.

| Method or check | How to use it |
|---|---|
| **Exhaustive** | Enumerate feasible subsets. |
| **Forward** | Add the best candidate. |
| **Backward** | Drop the least useful feature. |
| **Bidirectional** | Allow addition and removal. |
| **Floating** | Revisit earlier removals. |
| **RFE** | Refit and eliminate weak model coefficients. |
| **RFECV** | Choose elimination depth by validation. |
| **Random subsets** | Sample under a feature budget. |
| **Genetic search** | Mutate subsets ranked by fitness. |
| **Beam search** | Retain several promising partial sets. |

## 6. Experiment

Run three forward steps on training folds and score the final subset on a held-out partition.

<details>
<summary>Worked solution</summary>

Record validation error and the selected column order. Never use the test loss to add another feature.

</details>

## 7. Problem set

1. Why can backward search fail in wide data?
2. Can the best subset change with the estimator?
3. Run three forward steps on training folds and score the final subset on a held-out partition.

[Open the problem set](../notebooks/23_wrapper_selection.ipynb) · [Filter Methods](../notes/22_filter_selection.md) · [Embedded Feature Selection](../notes/24_embedded_selection.md) · [Specialized Cross-Validation](../notes/31_specialized_cv.md)

Further reading · [Selection](https://scikit-learn.org/stable/modules/feature_selection.html) · [Nested](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

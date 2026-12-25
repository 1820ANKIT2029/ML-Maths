# 12.8b · Wrapper Methods

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/23_wrapper_selection.md) · [Lecture](../lectures/23_wrapper_selection.md) · [Notebook](../notebooks/23_wrapper_selection.ipynb)

### 1. The Big Picture (What & Why)

**Is the best feature on its own the best addition to a model?**

A wrapper evaluates a subset by actually fitting the intended learner. Like choosing a second teammate, the value depends on what is already present. Search can become costly and can overfit validation folds.

### 2. How It Works (Intuition & Algorithm)

~~~text
Propose candidate subsets
      |
      v
Compare each on identical inner splits
      |
      v
Refit selected columns and evaluate on independent rows
~~~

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

### 3. Visual / Diagram

![Wrapper Methods · Forward search commits to one branch at the first step. A better pair may require discarding the initial winner.](../diagrams/23_wrapper_selection.svg)

Forward search commits to one branch at the first step. A better pair may require discarding the initial winner.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Full features** by **Column map**. Predict the shape of **Chosen order** and compute its top-left entry.

![Full features times Column map gives Chosen order](../diagrams/matrix/23_wrapper_selection.svg)

$$
\begin{bmatrix}1&4&2\\2&3&5\end{bmatrix}\quad\times\quad\begin{bmatrix}0&1\\0&0\\1&0\end{bmatrix}=\begin{bmatrix}2&1\\5&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (4)(0) + (2)(1)=2$. The third feature becomes the first output. Keep that order when passing serving rows to the fitted estimator.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Subset budget | allowed features | missed signal | selection noise |

**Strength.** Learner-specific interactions can influence selection.

**Assumptions and limitations.** Greedy steps can miss joint effects.

**Time and space.** Selecting k from d uses $K[kd-k(k-1)/2]$ forward fits, plus refitting. Sequential search stores one current model and candidate scores.

### 6. Practical Checks & Companion Notebook

**Experiment.** Run three forward steps on training folds and score the final subset on a held-out partition.

**Sanity check.** Record validation error and the selected column order. Never use the test loss to add another feature.

[Open the problem set](../notebooks/23_wrapper_selection.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why can backward search fail in wide data?**

<details>
<summary>Worked solution</summary>

The full starting model may be ill-conditioned or too expensive to fit even once.

</details>

**Related topics.** [Filter Methods](../notes/22_filter_selection.md) · [Embedded Feature Selection](../notes/24_embedded_selection.md) · [Specialized Cross-Validation](../notes/31_specialized_cv.md)

Further reading · [Selection](https://scikit-learn.org/stable/modules/feature_selection.html) · [Nested](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

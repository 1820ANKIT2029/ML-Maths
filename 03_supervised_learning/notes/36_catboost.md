# 03.6i · CatBoost

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/36_catboost.md) · [Worked matrix example](../lectures/36_catboost.md#worked-matrix-example) · [Colab notebook](../notebooks/36_catboost.ipynb)

### 1. The Big Picture (What & Why)

**How can a rare category be useful without revealing the current row's target?**

- **What is it?** CatBoost learns from categories such as seller or district without letting a training row reveal its own target through its category summary.
- **Why do we use it?** Full-data target means let rare categories reveal their own labels. Ordered statistics use earlier examples to reduce this leakage.
- **Real-World Analogy:** Predict today's sales using the history available before today, then add today's outcome to the record.
- **Best Used For:** Tabular learning with many categorical columns, such as delivery times by zone and seller.

### 2. How It Works (Intuition & Algorithm)

1. Mark categorical columns and construct ordered, smoothed summaries where needed.
2. Build trees from numeric and categorical features. Ordered boosting uses prefix-based predictions to compute training corrections.
3. Add scaled trees and apply training-derived statistics to unseen rows.

### 3. Visual / Diagram

```text
order: west(8) -> east(4) -> west(12)
third row's west history: [8] + prior
its own 12 enters only later histories
```

![At the fourth position, shop A has two earlier orders with one return. Shop B is excluded and the current outcome is hidden until the statistic is computed.](../diagrams/36_catboost.svg)

*Only earlier orders from A enter the count. With a prior of 0.5 worth one order, the fourth input is (1 + 0.5) / (2 + 1) = 0.5.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. The $n$ training rows are shown in one random ordering. A smaller index means the example appears earlier in that ordering.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $C,\ y$ | $n\times K,\ n\times1$ | One-hot representation of $K$ categories in permutation order, and the targets in that order. |
| $M$ | $n\times n$ | Earlier-match indicator. $M_{ij}=1$ when $j<i$ and the two rows have the same category. |
| $p,\ a$ | $1$ | Prior category mean and its positive weight in pseudo-observations. |
| $t,\ \mathbf1_n$ | $n\times1$ | Ordered category feature and ones vector. $\oslash$ divides corresponding entries. |
| $F_T,\ h_t,\ \eta$ | $\text{function},\ \text{function},\ 1$ | Prediction after $T$ rounds, correction tree in one round and step size. |

**Model / Hypothesis Equation (Normal Form):** $F_T(x)=F_0+\eta\sum_{t=1}^T h_t(x)$ with initial score $F_0$, trees $h_t$ and rate $\eta$. The subscript $t$ indexes rounds. The separate vector $t$ below illustrates an ordered feature.

**Loss / Objective Function:** For regression minimize squared error $\sum_i(y_i-F(x_i))^2$ with regularized leaf updates. In the simplified statistic $y$ is the training target. Actual categorical statistics can also use thresholded labels or counts.

**How the equations follow**

Because each category row contains a single 1, $(CC^\top)_{ij}$ is one exactly when the categories match. Removing the diagonal and upper triangle leaves only earlier matches.

$$
S_i=\sum_{j<i}M_{ij}y_j,\qquad N_i=\sum_{j<i}M_{ij},\qquad t_i=\frac{S_i+ap}{N_i+a}.\tag{1}
$$

When the category is new, $S_i=N_i=0$ and the feature equals $p$. With many matches it approaches their mean. The current target $y_i$ never appears in its own numerator. This statistic concerns feature construction. Ordered boosting also uses earlier rows when computing training predictions for loss corrections.

**Matrix form**

$$
M_{ij}=\mathbf1[j<i]\,(CC^\top)_{ij},\qquad t=(My+ap\mathbf1_n)\oslash(M\mathbf1_n+a\mathbf1_n)\tag{2}
$$

The product $CC^\top$ flags matching categories. Keeping only entries below its diagonal removes the current and later labels. This matrix illustrates one ordered statistic, separate from the gradient-fitting procedure.

**Optimization / Update Rule:** For a category with earlier sum $S$ and count $N$, use $(S+ap)/(N+a)$ before adding this row to the totals. Fit trees to loss corrections. For unit curvature and L2 penalty $\lambda$, the update for leaf $j$ is $w_j=\sum_{i\in j}(y_i-F(x_i))/(n_j+\lambda)$, where $n_j$ counts its rows and $F$ is the current ensemble.

**Worked example**

$$
C=\begin{bmatrix}1&0\\0&1\\1&0\\1&0\end{bmatrix},\quad M=\begin{bmatrix}0&0&0&0\\0&0&0&0\\1&0&0&0\\1&0&1&0\end{bmatrix}\tag{3}
$$

$$
y=\begin{bmatrix}1\\0\\0\\1\end{bmatrix},\quad My=\begin{bmatrix}0\\0\\1\\1\end{bmatrix},\quad t=\begin{bmatrix}.5\\.5\\.75\\.5\end{bmatrix}\tag{4}
$$

For shops A, B, A, A with $a=1$ and $p=0.5$, the fourth row sees only rows one and three. Its value is $(1+0.5)/(2+1)$. A running sum and count per shop give the same statistic.

**Trace one matrix entry**

![Read the fourth shop statistic before smoothing. Earlier matches M (4 by 4) times Labels y (4 by 1) gives Prior returns (4 by 1). Row 4, column 1 gives 1.](../diagrams/matrix/36_catboost.svg)

Rows one and three contribute. Add the prior mass 0.5 and divide by the two matches plus one pseudo-observation.

**Key Assumptions:** Categories have repeatable information. Random permutations require exchangeability. For temporal data respect time order during validation.

#### Further analysis

**How much can a prior protect a rare category?**

Suppose a category has m earlier labels and a fixed prior worth a pseudo-count a. Bound the change in the next ordered statistic if exactly one earlier binary label flips. What if the current label flips?

<details>
<summary>Worked argument</summary>

For earlier label sum $S$ and prior probability $p$, the statistic is $T=(S+ap)/(m+a)$ with $a>0$. A previous binary flip changes $S$ by one in magnitude, so

$$
|\Delta T|=1/(m+a).\tag{5}
$$

The current row's own label has effect zero because it is absent from $S$. A larger prior reduces sensitivity but pulls rare categories more strongly toward $p$. The calculation assumes the prior itself is fixed independently of the row being encoded.

</details>

[Full lecture and related problem](../lectures/36_catboost.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| depth | Symmetric tree depth | Missed interactions | Exponential leaf growth |
| l2_leaf_reg | Leaf regularization | Noisy rare groups | Weak corrections |
| iterations | Boosting rounds | Underfitting | Possible overfit |

**Strengths (Pros):**

- Handles categorical inputs
- Reduces self-label leakage

**Weaknesses (Cons):**

- Extra processing for categories
- Wide symmetric trees use memory

**Time & Space Complexity:** One ordered statistic pass takes expected $O(n)$ time and $O(K)$ space. For $T$ symmetric trees of depth $D$, scanning $m$ candidate tests per level costs $O(TDnm)$ in a direct implementation. Store $O(T2^D)$ leaf values plus category tables. Score in $O(TD)$ time plus lookups using constant tree workspace.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Provide categorical strings and identify their columns. Fill missing categories with a distinct string. Keep numeric features numeric. Do not precompute target means.

**Sanity Check:** Compare held-out error for frequent, rare and unseen categories. Inspect the first occurrence of a category, which should use only prior information in this example.

**Before the experiment.** Flip only the second outcome, the sole observation for shop B. Compare full-group means and ordered statistics.

**Practice:** [Open the Colab notebook](../notebooks/36_catboost.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Ordered categorical statistics and ordered boosting address different sources of leakage. A target mean computed before splitting bypasses both protections.
- **Related Topics:** [LightGBM](35_lightgbm.md) · [XGBoost](34_xgboost.md) · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

#### Problems

1. Which entries in $M$ guarantee that changing the last label cannot change any training encoding?
2. Suppose a category has m earlier labels and a fixed prior worth a pseudo-count a. Bound the change in the next ordered statistic if exactly one earlier binary label flips. What if the current label flips?
3. Change a single label in a sequence from the same category. Compare the entire sequence of ordered encodings before and after the change.

<details>
<summary>Check your reasoning</summary>

The final column is zero because no training row comes later. A future observation from A can use that last label once it is known.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/36_catboost.ipynb)

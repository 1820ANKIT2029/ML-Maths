# 03.5b · Regression Trees

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/25_regression_trees.md) · [Worked matrix example](../lectures/25_regression_trees.md#worked-matrix-example) · [Colab notebook](../notebooks/25_regression_trees.ipynb)

### 1. The Big Picture (What & Why)

**Where should a staircase approximation place its first step?**

- **What is it?** A regression tree divides the data into regions and predicts a number for each one. With squared error, that number is the average training target in the region.
- **Why do we use it?** A global line smooths over abrupt changes. Splitting the input space lets different groups have different expected outcomes.
- **Real-World Analogy:** Use one price for parcels under a weight limit and another price above it.
- **Best Used For:** Numeric targets in tabular data with jumps or interactions, such as service times by queue length.

### 2. How It Works (Intuition & Algorithm)

1. Consider a threshold and divide the targets into two groups.
2. Fit a mean to each group and measure the fall in squared error.
3. Keep the best valid split and repeat. Route a new row to its leaf mean.

### 3. Visual / Diagram

```text
             queue <= 3?
              /       \
times [2,4,6]          [8,12]
predict 4              predict 10
```

![A cut at 2.5 changes the single prediction of 5 into 2 for the left pair and 8 for the right pair. Observations are 1, 3, 7 and 9.](../diagrams/25_regression_trees.svg)

*The two new predictions leave four residuals of magnitude 1. The total squared error falls from 40 to 4.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $n$ counts training observations. An indicator $\mathbf1[E]$ equals 1 when condition $E$ holds and 0 otherwise.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $R_j,\ L$ | $\text{region},\ 1$ | Region of leaf $j$ and total number of nonempty leaves. |
| $Z,\ y$ | $n\times L,\ n\times1$ | Membership matrix $Z_{ij}=\mathbf1[x_i\in R_j]$ and numeric training targets. |
| $w,\ \hat y$ | $L\times1,\ n\times1$ | One prediction per leaf and the prediction for each training row. |
| $n_j,\ \bar y_j$ | $1$ | Number of rows in leaf $j$ and their mean target. |

**Model / Hypothesis Equation (Normal Form):** $\hat f(x)=\sum_j w_j\mathbf1[x\in R_j]$ for disjoint regions $R_j$ and constant leaf values $w_j$.

**Loss / Objective Function:** Minimize the sum of squared distances between targets $y_i$ and their leaf means. Each candidate split is compared with one unsplit mean.

**How the equations follow**

Each row selects a single leaf. The squared loss for a fixed partition therefore separates into independent sums, one per leaf.

$$
J=\sum_{j=1}^L\sum_{i:x_i\in R_j}(y_i-w_j)^2,\quad \frac{\partial J}{\partial w_j}=2n_j w_j-2\sum_{i:x_i\in R_j}y_i.\tag{1}
$$

A zero derivative gives $w_j=\bar y_j$. No observation can enter two different leaves, so distinct columns of $Z$ have dot product zero. The diagonal of $Z^\top Z$ holds leaf sizes while $Z^\top y$ collects target sums. Dividing the latter by the former gives every fitted value.

**Matrix form**

$$
\hat y=Zw,\quad \min_w\|y-Zw\|^2\quad\Longrightarrow\quad Z^\top Z w=Z^\top y\tag{2}
$$

**Optimization / Update Rule:** Use the displayed mean solution for each side. Choose the largest parent error minus combined child error, then enforce depth and size limits.

**Worked example**

$$
Z=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix},\qquad y=\begin{bmatrix}1\\3\\7\\9\end{bmatrix}\tag{3}
$$

$$
\begin{bmatrix}2&0\\0&2\end{bmatrix}w=\begin{bmatrix}4\\16\end{bmatrix},\quad w=\begin{bmatrix}2\\8\end{bmatrix},\quad Zw=\begin{bmatrix}2\\2\\8\\8\end{bmatrix}\tag{4}
$$

The squared residuals sum to 4. A single leaf predicts 5 and has squared error 40. The proposed cut therefore removes 36. Searching for the split changes $Z$ itself.

**Trace one matrix entry**

![Collect target sums before computing means. Routing Zᵀ (2 by 4) times Targets y (4 by 1) gives Leaf sums (2 by 1). Row 2, column 1 gives 16.](../diagrams/matrix/25_regression_trees.svg)

Only the last two observations enter the second total. Dividing by the leaf size 2 gives the fitted value 8.

**Key Assumptions:** Local averages are meaningful and each leaf can gather enough comparable examples.

#### Further analysis

**How can we score every threshold in a single scan?**

Derive the squared-error reduction from the two child counts and sums. Assume the feature is already sorted with distinct values.

<details>
<summary>Worked argument</summary>

For a leaf with $m$ observations, response sum $S$ and squared sum $Q$, fitting its mean gives residual sum $Q-S^2/m$. The squared sums of two children add back to the parent value and cancel.

$$
\Delta=\frac{S_L^2}{m_L}+\frac{S_R^2}{m_R}-\frac{(S_L+S_R)^2}{m_L+m_R}.\tag{5}
$$

Move one observation at a time from right to left and update just the sums and counts. After sorting, the scan is linear. For tied feature values, move the entire tied group before scoring the next threshold.

</details>

[Full lecture and related problem](../lectures/25_regression_trees.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| max_depth | Allowed splits per path | Misses changes | Memorizes outliers |
| min_samples_leaf | Smallest group | Noisy averages | Misses sharp steps |

**Strengths (Pros):**

- Handles interactions
- Easy to trace a prediction

**Weaknesses (Cons):**

- Discontinuous outputs
- Cannot extrapolate beyond observed target range

**Time & Space Complexity:** For $d$ features and depth $D$, sorting at each node costs at most $O(dnD\log n)$ time. Store $O(nd+L)$ including the data. A query costs $O(D)$ time and $O(1)$ extra space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Plot predictions over a sorted feature grid. Check validation MAE and how many observations support each step.

**Before the experiment.** Recover every split gain using cumulative sums and compare with the direct residual calculation.

**Practice:** [Open the Colab notebook](../notebooks/25_regression_trees.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** An average is optimal for squared loss. Absolute loss calls for a median.
- **Related Topics:** [Decision Trees (ID3, C4.5, CART)](24_decision_trees.md) · [Pruning Techniques](26_pruning.md) · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

#### Problems

1. Why avoid adding an intercept to this full indicator matrix?
2. Derive the squared-error reduction from the two child counts and sums. Assume the feature is already sorted with distinct values.
3. Use cumulative sums to find the best split for responses 1, 2, 6 and 7. Verify the gains by recomputing both sample means at every candidate.

<details>
<summary>Check your reasoning</summary>

Each row has one active leaf, so the columns already sum to $\mathbf1_n$. An added intercept makes the coefficient representation nonunique.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/25_regression_trees.ipynb)

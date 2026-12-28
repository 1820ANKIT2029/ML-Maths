# 03.6a · Random Forests

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/28_random_forests.md) · [Worked matrix example](../lectures/28_random_forests.md#worked-matrix-example) · [Colab notebook](../notebooks/28_random_forests.ipynb)

### 1. The Big Picture (What & Why)

**Why can adding more trees stop helping even when their individual predictions vary?**

- **What is it?** A random forest combines trees trained on different samples. At each split a tree can choose from only a random subset of the features.
- **Why do we use it?** One tree is sensitive to small data changes. Bootstrap rows and random feature subsets make individual errors less likely to coincide.
- **Real-World Analogy:** Average estimates from inspectors who see different records and check different clues.
- **Best Used For:** Mixed tabular classification and regression with feature interactions, such as detecting defective products.

### 2. How It Works (Intuition & Algorithm)

1. Draw a bootstrap sample per tree.
2. At each node search thresholds on a randomly chosen subset of columns.
3. Grow trees independently and average predictions or class probabilities.

### 3. Visual / Diagram

```text
rows -> bootstrap 1 -> random feature splits -> p1 --+
     -> bootstrap 2 -> random feature splits -> p2 --+-> mean
     -> bootstrap 3 -> random feature splits -> p3 --+
```

![For individual variance 4, independent tree averages approach zero variance. With correlation 0.25 they approach 1, and with correlation 0.8 they approach 3.2.](../diagrams/28_random_forests.svg)

*At correlation 0.25, increasing the forest from 3 to 30 trees reduces variance from 2 to 1.1. The remaining shared component is 1.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Each column corresponds to one of $B$ trees. The covariance calculation concerns repeated fits at a single fixed input.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $B,\ f_b(x)$ | $1$ | Number of trees and output of tree $b$ for one query, either a numeric prediction or one class probability. |
| $F,\ \bar f$ | $q\times B,\ q\times1$ | Predictions on $q$ queries and their per-query forest means. |
| $\Sigma$ | $B\times B$ | Covariance matrix of the tree predictions for one fixed input across repeated training samples and random choices. |
| $v,\ \rho$ | $1$ | Common variance of one tree and common correlation between different trees in the simplified calculation. |
| $I_B,\ \mathbf1_B$ | $B\times B,\ B\times1$ | Identity and ones vector. $\mathbf1_B\mathbf1_B^\top$ is a square matrix of ones. |

**Model / Hypothesis Equation (Normal Form):** $\hat f(x)=B^{-1}\sum_{b=1}^B f_b(x)$ for tree outputs $f_b$. For classification compare the averaged probabilities for each class.

**Loss / Objective Function:** Each classification tree greedily lowers weighted impurity, such as $1-\sum_c p_c^2$ for node proportions $p_c$. Regression trees can minimize squared error locally.

**How the equations follow**

For prediction, every tree receives weight $1/B$. For uncertainty, the variance of a sum includes every pair of covariances. With common variance $v$, each diagonal contributes $v$ and each off-diagonal term contributes $\rho v$.

$$
\operatorname{Var}(\bar f_i)=\frac{Bv+B(B-1)\rho v}{B^2}.\tag{1}
$$

The denominator is squared because variance scales with the square of the averaging weight. Independent errors give $v/B$. Perfectly correlated errors give $v$ regardless of tree count. Random feature subsets can help by lowering correlation.

**Matrix form**

$$
\bar f=F\mathbf1_B/B,\qquad \Sigma=v[(1-\rho)I_B+\rho\mathbf1_B\mathbf1_B^\top]\tag{2}
$$

$$
\operatorname{Var}(\bar f_i)=\frac{\mathbf1_B^\top\Sigma\mathbf1_B}{B^2}=v\left(\rho+\frac{1-\rho}{B}\right)\tag{3}
$$

With $v>0$ and $\rho$ fixed as $B$ grows, the limiting variance is $v\rho$. For $B>1$ the common correlation must satisfy $\rho\ge-1/(B-1)$ because $\operatorname{Var}(\sum_b f_b)=Bv[1+(B-1)\rho]\ge0$. A fixed negative correlation cannot persist as $B$ grows without bound.

**Optimization / Update Rule:** Fit each tree separately. Adding tree $B$ updates the average to $\bar f_{B-1}+(f_B-\bar f_{B-1})/B$. The variance formula shows why correlated errors remain.

**Worked example**

$$
F=\begin{bmatrix}0.8&0.2&0.75\\0.2&0.3&0.1\end{bmatrix},\quad \bar f=\tfrac13F\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}7/12\\1/5\end{bmatrix}\tag{4}
$$

At threshold 0.5 the first row is positive and the second negative. Each tree has equal weight regardless of leaf size. For the separate regression example in the figure, $v=4$ and $\rho=0.25$ give $1+3/B$.

**Trace one matrix entry**

![Average across trees for each query. Tree predictions (2 by 3) times Equal weights (3 by 1) gives Forest mean (2 by 1). Row 1, column 1 gives 7/12.](../diagrams/matrix/28_random_forests.svg)

The first row averages to 7/12. Each tree has the same weight even though the reached leaves have different sample sizes.

**Key Assumptions:** Resampling assumes interchangeable rows. Trees should contain useful signal and make partly different errors. Equal correlation is only for the variance illustration.

#### Further analysis

**How often can a tree see an informative feature?**

At a node, 3 of 10 features carry useful information. Compute the chance that a random subset of four distinct candidates includes at least one useful feature.

<details>
<summary>Worked argument</summary>

Let $d$ denote all features, $s$ useful features and $m$ the number sampled uniformly without replacement. Counting all-uninformative subsets gives

$$
P(\text{useful candidate})=1-\frac{\binom{d-s}{m}}{\binom d m}.\tag{5}
$$

For four candidates this is $1-35/210=5/6$. Increasing the candidate count improves access to signal. It can also cause many trees to select the same strong split. This calculation concerns the candidate set before evaluating actual gains.

</details>

[Full lecture and related problem](../lectures/28_random_forests.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| max_features | Columns per split | Weak trees | Highly correlated trees |
| n_estimators | Tree count | Variable predictions | Diminishing returns for extra cost |
| min_samples_leaf | Minimum support | Noisy leaves | Overly coarse predictions |

**Strengths (Pros):**

- Handles interactions
- Out-of-bag diagnostics

**Weaknesses (Cons):**

- High memory use
- Limited extrapolation

**Time & Space Complexity:** For $n$ rows and $m$ candidate features, efficient balanced fitting is roughly $O(Bmn\log n)$ time and $O(Bn)$ nodes for fixed class count. Depth $D$ gives $O(BD)$ prediction time and constant streaming workspace.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Plot out-of-bag error versus tree count. Compare its plateau with a held-out score to see whether more trees are worth the cost.

**Before the experiment.** Double the forest size repeatedly. Compare trees with independent prediction errors to trees with strongly correlated errors.

**Practice:** [Open the Colab notebook](../notebooks/28_random_forests.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** More trees reduce the varying part of prediction error. Shared bias and correlation remain.
- **Related Topics:** [Extra Trees (Extremely Randomized Trees)](27_extra_trees.md) · [Bagging (Bootstrap Aggregating)](29_bagging.md) · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

#### Problems

1. What happens when the trees move in perfect agreement?
2. At a node, 3 of 10 features carry useful information. Compute the chance that a random subset of four distinct candidates includes at least one useful feature.
3. Enumerate candidate subsets and compare the exact fraction with the combinatorial answer for several subset sizes.

<details>
<summary>Check your reasoning</summary>

At $\rho=1$ the variance stays at $v$. Adding copies cannot remove shared errors. Random feature selection can lower correlation but can also weaken individual trees.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/28_random_forests.ipynb)

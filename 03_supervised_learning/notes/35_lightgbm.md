# 03.6h · LightGBM

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/35_lightgbm.md) · [Worked matrix example](../lectures/35_lightgbm.md#worked-matrix-example) · [Colab notebook](../notebooks/35_lightgbm.ipynb)

### 1. The Big Picture (What & Why)

**How can a tree spend its next split where it reduces the most loss?**

- **What is it?** LightGBM groups feature values into bins and expands the leaf with the most promising split. Difficult regions can grow deeper than the rest of the tree.
- **Why do we use it?** Level-wise growth can spend effort on easy regions. Best-first growth allocates the next split wherever estimated improvement is largest.
- **Real-World Analogy:** Send the next repair crew to the outstanding job with the greatest payoff.
- **Best Used For:** Large tabular classification or regression tasks with uneven local complexity.

### 2. How It Works (Intuition & Algorithm)

1. Bin continuous features and accumulate loss derivatives.
2. Find each leaf's strongest valid split, then grow the leaf with the highest gain.
3. Repeat until the leaf budget is reached. Add the scaled tree and start another round.

### 3. Visual / Diagram

```text
leaf A: best gain 1.2 --+
leaf B: best gain 4.8 --+-> split B next
leaf C: best gain 0.7 --+
```

![The root gives candidates L with gain 8 and R with gain 3. Splitting L produces LL with gain 5 and LR with gain 1. LL is selected before R.](../diagrams/35_lightgbm.svg)

*Once L has split, compare all three available gains. LL wins with 5, even though R is closer to the root.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $b$ counts bins for a feature. A cut index $s$ denotes a boundary between two consecutive bins.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $B,\ g,\ h$ | $n\times b,\ n\times1,\ n\times1$ | For one feature, bin membership of $n$ rows among $b$ bins, then loss gradients and curvatures. |
| $T,\ L$ | $b\times2,\ (b-1)\times b$ | Histogram of gradient and curvature totals, and the prefix matrix $L_{ij}=\mathbf1[j\le i]$. |
| $T_L,\ T_R$ | $(b-1)\times2$ | Left and right totals for each possible internal bin boundary. |
| $\Delta_{\ell s},\ G,\ H$ | $1$ | Gain at leaf $\ell$ and split $s$, and the sums of gradients and curvatures in a node. |
| $w,\ \lambda,\ \eta$ | $1$ | Leaf correction, L2 strength and learning rate. $\mathbf1_b$ is a column of $b$ ones. |

**Model / Hypothesis Equation (Normal Form):** $F_t(x)=F_{t-1}(x)+\eta w_{j(x)}$ with learning rate $\eta$ and new leaf value $w_{j(x)}$.

**Loss / Objective Function:** For each candidate leaf, let $g$ and $h$ collect first and second derivatives of the loss with respect to current predictions. Sum them within that leaf to get $G,H$. Minimize $Gw+(H+\lambda)w^2/2$ with L2 strength $\lambda$ and no L1 term here.

**How the equations follow**

Each row of $B$ contains one 1. Multiplication by $B^\top$ collects observations in the same bin. Prefix row $i$ then includes every bin through $i$ in the left child. Subtract each left total from the full total for the right child.

$$
\Delta_{\ell s}=\tfrac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G_P^2}{H_P+\lambda}\right].\tag{1}
$$

Here $L,R,P$ in the subscripts denote the two children and their parent. The expression follows by minimizing the quadratic leaf cost independently in each node. First find the best valid cut in each leaf. Then compare these gains across leaves, even at different depths.

**Matrix form**

$$
T=B^\top[g,\ h],\qquad T_L=LT,\qquad T_R=\mathbf1_{b-1}(\mathbf1_b^\top T)-T_L\tag{2}
$$

$$
(\ell^*,s^*)=\arg\max_{\ell,s}\Delta_{\ell s}\tag{3}
$$

There are two comparisons. A prefix scan finds the best cut inside each leaf. The best-first rule then compares those winning gains across all current leaves.

**Optimization / Update Rule:** Set $w=-G/(H+\lambda)$. Gain $\Delta_{\ell s}$ for cut $s$ in leaf $\ell$ is the sum of child values of $G^2/[2(H+\lambda)]$ minus the parent's value. Respect support and depth constraints.

**Worked example**

$$
T=\begin{bmatrix}3&2\\-1&1\\-2&1\end{bmatrix},\qquad \begin{bmatrix}1&0&0\\1&1&0\end{bmatrix}T=\begin{bmatrix}3&2\\2&3\end{bmatrix}\tag{4}
$$

$$
\Delta=\begin{bmatrix}1&3\\5&2\end{bmatrix}\quad\Longrightarrow\quad (\ell^*,s^*)=(2,1)\tag{5}
$$

For the histogram, total $(G,H)=(0,4)$ minus left totals gives right totals $(-3,2)$ and $(-2,1)$. The separate illustrative gain matrix has leaves as rows and candidates as columns. Its largest entry selects the second leaf and its first split.

**Trace one matrix entry**

![Compute left statistics for every possible cut. Prefix matrix L (2 by 3) times Histogram T (3 by 2) gives Left totals (2 by 2). Row 2, column 1 gives 2.](../diagrams/matrix/35_lightgbm.svg)

After the first two bins the left gradient is 3 − 1 = 2. The adjacent Hessian total is 2 + 1 = 3.

**Key Assumptions:** Binning preserves useful thresholds. Leaves need enough data to justify uneven growth.

#### Further analysis

**Does an unbiased gradient estimate give an unbiased split score?**

A retained gradient contributes 5. Two smaller gradients are 1 and minus 1. Sample exactly one of the small gradients and double it. Compare the expected gradient sum and its squared score with the exact values.

<details>
<summary>Worked argument</summary>

Let the exact gradient sum be $G=5$. The reweighted sum $\hat G$ is 7 or 3 with equal probability. For fixed positive denominator $D$ in a quadratic leaf score,

$$
E[\hat G^2/D]=\frac{G^2+\operatorname{Var}(\hat G)}{D}=\frac{29}{D}.\tag{6}
$$

The exact score is $25/D$. Reweighting recovers a linear sum in expectation, yet squaring introduces a variance term. This illustration holds the Hessian denominator fixed. With random denominators and parent subtraction, the direction of bias in an entire split gain needs a separate analysis.

</details>

[Full lecture and related problem](../lectures/35_lightgbm.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| num_leaves | Leaves per tree | Too few regions | Deep narrow paths |
| min_child_samples | Approximate minimum leaf support | Fragile splits | Hides local patterns |
| max_bin | Threshold resolution | Coarse decisions | Larger histograms |

**Strengths (Pros):**

- Fast histogram reuse
- Focuses on difficult regions

**Weaknesses (Cons):**

- Can grow unbalanced trees
- Sensitive to small leaves

**Time & Space Complexity:** For $T$ rounds, $d$ features, maximum depth $D$ and $J$ leaves, basic histogram work is $O(Td(nD+bJ))$ time. Bins, cached histograms and trees use $O(nd+Jdb+TJ)$ space. Score in $O(TD)$ time with constant workspace.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Compare validation error and the smallest leaf sizes as the leaf budget grows. Check actual depths too.

**Before the experiment.** Simulate three best-first choices. Which branch gets split before its sibling?

**Practice:** [Open the Colab notebook](../notebooks/35_lightgbm.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** A tree with eight leaves can reach depth seven. A leaf limit alone does not enforce balanced growth.
- **Related Topics:** [XGBoost](34_xgboost.md) · [Histogram-based Gradient Boosting](38_histogram_boosting.md) · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

#### Problems

1. When does a deeper node get expanded before a shallower node?
2. A retained gradient contributes 5. Two smaller gradients are 1 and minus 1. Sample exactly one of the small gradients and double it. Compare the expected gradient sum and its squared score with the exact values.
3. Enumerate the two equally likely estimates. Verify the gap between the average squared score and the full score using the variance identity.

<details>
<summary>Check your reasoning</summary>

When its best valid gain exceeds the best gain of every other available leaf. A fixed leaf budget therefore need not yield a balanced tree.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/35_lightgbm.ipynb)

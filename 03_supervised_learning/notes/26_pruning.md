# 03.5c · Pruning Techniques

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/26_pruning.md) · [Worked matrix example](../lectures/26_pruning.md#worked-matrix-example) · [Colab notebook](../notebooks/26_pruning.ipynb)

### 1. The Big Picture (What & Why)

**How much training accuracy should we give up to remove a branch?**

- **What is it?** Pruning simplifies a fitted tree by replacing branches with single leaves. A branch survives only if it improves the fit enough to justify its size.
- **Why do we use it?** Deep trees keep small training improvements that often disappear on new data. Pruning prices each extra leaf.
- **Real-World Analogy:** Remove a branch from a checklist if its extra question rarely changes the correct answer.
- **Best Used For:** Overgrown classification or regression trees where smaller rules and stable validation scores matter.

### 2. How It Works (Intuition & Algorithm)

1. Grow a large tree on training rows.
2. Compute the increase in risk per leaf removed and collapse weakest branches first.
3. Validate candidate penalties, refit on training data and use the retained leaf predictions.

### 3. Visual / Diagram

```text
before:    test?             after: one leaf
           /   \      ->     risk increases 0.03
         L1     L2           one leaf saved
```

![As the leaf penalty rises the cheapest tree moves from three leaves to two at 0.015, then to one at 0.025.](../diagrams/26_pruning.svg)

*At a penalty of 0.02, the three-leaf and one-leaf trees tie. The two-leaf tree beats both with a cost of 0.115.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. In this calculation $i$ indexes candidate trees and $j$ indexes penalty values.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $T,\ T_\alpha$ | $\text{trees}$ | Candidate subtree and best retained tree at penalty $\alpha$. |
| $R(T),\ L(T),\ \alpha$ | $1$ | Training risk, number of terminal leaves and the price of each leaf in risk units. |
| $r,\ l$ | $m\times1$ | Risks and leaf counts for $m$ candidate subtrees of a grown tree. |
| $a,\ C$ | $q\times1,\ m\times q$ | Grid of $q$ penalties and total costs. Entry $(i,j)$ is the cost of candidate $i$ at penalty $a_j$. |
| $\alpha_{\rm tie}$ | $1$ | Penalty where keeping a branch and replacing it by one leaf cost the same. |

**Model / Hypothesis Equation (Normal Form):** $\hat f_\alpha(x)=f_{T_\alpha}(x)$ where $T_\alpha$ is the selected subtree and $f$ returns the reached leaf prediction.

**Loss / Objective Function:** Minimize $R(T)+\alpha L(T)$, with $R$ the sum of sample-weighted leaf impurities, $L$ the leaf count and $\alpha$ the cost per leaf.

**How the equations follow**

Suppose a branch contains $L$ leaves, has risk $R_s$ and would have risk $R_c$ if collapsed. Contributions from the rest of the tree cancel when comparing these choices.

$$
R_s+\alpha L\le R_c+\alpha\quad\Longleftrightarrow\quad R_c-R_s\ge\alpha(L-1).\tag{1}
$$

The extra leaves must save at least their combined penalty. Equating both sides gives the break-even value below. For a grid of penalties, the first row of the right-hand matrix copies the risk term and the second scales each candidate's leaf count.

**Matrix form**

$$
C=[r,\ l]\begin{bmatrix}\mathbf1_q^\top\\a^\top\end{bmatrix},\quad C_{ij}=r_i+a_j l_i\tag{2}
$$

$$
\alpha_{\rm tie}=\frac{R(\text{collapsed leaf})-R(\text{subtree})}{L_{\rm subtree}-1}\tag{3}
$$

Subtract the collapsed cost from the subtree cost. At a tie the reduction in training risk exactly pays for the $L_{\rm subtree}-1$ extra leaves.

**Optimization / Update Rule:** Compute the tie penalty above for every internal node. Collapse the smallest ratio, update ancestors and repeat to form a nested path. The notebook’s quick fit demonstrates one fixed penalty.

**Worked example**

$$
\begin{bmatrix}0.060&3\\0.075&2\\0.100&1\end{bmatrix}\begin{bmatrix}1&1&1\\0.01&0.02&0.03\end{bmatrix}=\begin{bmatrix}0.090&0.120&0.150\\0.095&0.115&0.135\\0.110&0.120&0.130\end{bmatrix}\tag{4}
$$

The column minima select three leaves, then two, then one. At 0.02 the two extreme candidates tie, yet the middle tree is cheaper. This matrix compares already constructed candidates. Weakest-link pruning generates a nested sequence of candidates.

**Trace one matrix entry**

![Evaluate every tree at the middle penalty. Risk and leaves (3 by 2) times Penalty column (2 by 1) gives Tree costs (3 by 1). Row 2, column 1 gives 0.115.](../diagrams/matrix/26_pruning.svg)

The second entry 0.115 is the minimum. Both the larger and the smaller tree cost 0.120.

**Key Assumptions:** The initial tree contains useful splits and validation data resemble deployment. A removed split cannot be restored by further pruning.

#### Further analysis

**Can a subtree be skipped along the pruning path?**

Compare candidate trees with 1, 2 and 4 leaves and respective training risks .30, .25 and .10. Determine whether the two-leaf tree ever minimizes penalized risk.

<details>
<summary>Worked argument</summary>

For leaf count $m$ write $C_m=R_m+\alpha m$. The two-leaf candidate must beat both endpoints simultaneously.

$$
C_2\le C_1\iff\alpha\le.05,\qquad C_2\le C_4\iff\alpha\ge.075.\tag{5}
$$

No penalty satisfies both inequalities. The other candidates tie at $\alpha=(.30-.10)/3=1/15$. Smaller penalties favor four leaves and larger penalties favor one. A search over penalties can skip an intermediate size entirely.

</details>

[Full lecture and related problem](../lectures/26_pruning.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| ccp_alpha | Leaf cost | Keeps brittle branches | Collapses useful structure |
| Initial max_depth | Starting tree size | Good branches never grow | Large pruning path |

**Strengths (Pros):**

- Reduces tree size
- Explicit complexity cost

**Weaknesses (Cons):**

- Cannot fix a poor root split
- Selection needs validation

**Time & Space Complexity:** Growing the initial tree on $n$ rows with $d$ features and depth $D_0$ takes up to $O(dnD_0\log n)$ time with per-node sorting and $O(nd)$ input storage. After growth, a pass over $M$ nodes costs $O(M)$ time and space. Repeated naive passes can cost $O(M^2)$ time. Score the retained tree in $O(D)$ time for depth $D$ and constant extra space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Plot leaf count and validation error versus penalty. Leaf count should never increase along one pruning path.

**Before the experiment.** Trace all three costs. Which candidate is cheapest when the two extremes cross?

**Practice:** [Open the Colab notebook](../notebooks/26_pruning.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Selecting the best penalty on the final test set makes its score optimistic. Use inner folds instead.
- **Related Topics:** [Decision Trees (ID3, C4.5, CART)](24_decision_trees.md) · [Regression Trees](25_regression_trees.md) · [Random Forests](28_random_forests.md)

#### Problems

1. Does minimizing the penalized training cost also choose the best penalty for new observations?
2. Compare candidate trees with 1, 2 and 4 leaves and respective training risks .30, .25 and .10. Determine whether the two-leaf tree ever minimizes penalized risk.
3. Compute the winning size on both sides of the crossing between the smallest and largest candidates. Check the tie itself.

<details>
<summary>Check your reasoning</summary>

No. Compare validation scores across penalties using identical folds. A larger penalty raises the cost of every given tree even when its selected subtree generalizes better.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/26_pruning.ipynb)

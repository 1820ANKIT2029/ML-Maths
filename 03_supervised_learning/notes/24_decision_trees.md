# 03.5a · Decision Trees (ID3, C4.5, CART)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/24_decision_trees.md) · [Worked matrix example](../lectures/24_decision_trees.md#worked-matrix-example) · [Colab notebook](../notebooks/24_decision_trees.ipynb)

### 1. The Big Picture (What & Why)

**Why can a column of unique customer IDs look like a perfect predictor?**

- **What is it?** A decision tree asks a sequence of questions about one feature at a time. Each answer sends the example down a branch until it reaches a prediction.
- **Why do we use it?** Linear scores miss conditional rules such as checking temperature only when pressure is high. Trees learn such interactions directly.
- **Real-World Analogy:** Follow a troubleshooting checklist where each answer determines the next question.
- **Best Used For:** Tabular classification with thresholds and interactions, such as routing service requests.

### 2. How It Works (Intuition & Algorithm)

1. Collect class counts at the root.
2. Score candidate questions and select a valid split with the largest gain.
3. Repeat within children until a stopping condition holds. Return the winning class at the reached leaf.

### 3. Visual / Diagram

```text
             temperature <= 30?
             /               \
          yes                 no
       normal           pressure <= 4?
                         /          \
                       watch       alert
```

![A queue threshold splits ten orders into a pure leaf of four late orders and a mixed leaf of two late and four on-time orders.](../diagrams/24_decision_trees.svg)

*Weight each child by the fraction of orders reaching it. The weighted Gini falls from 0.48 to about 0.267.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $Y,\ Z$ | $n\times K,\ n\times L$ | One-hot labels for $K$ classes and the routing indicators for $L$ children of a proposed split at a node with $n$ rows. |
| $N,\ s$ | $L\times K,\ L\times1$ | Counts by child and class, then total child sizes. $\mathbf1_K$ is a column of ones. |
| $P,\ j(x)$ | $L\times K,\ 1$ | Class fractions in each child and the index reached by an input. The same counting rule applies to final leaves. |
| $G,\ \Delta G$ | $L\times1,\ 1$ | Child Gini impurities and the reduction relative to the parent. Zero impurity means a pure group. |

**Model / Hypothesis Equation (Normal Form):** $\hat p_c(x)=P_{j(x),c}$ where $j(x)$ is the final leaf reached and $P$ holds class fractions.

**Loss / Objective Function:** CART can maximize Gini reduction $\Delta G$. ID3 uses entropy reduction with $H(p)=-\sum_c p_c\log_2 p_c$. C4.5 uses gain ratio, dividing information gain by branch entropy among eligible splits. Here $p_c$ is the fraction in class $c$ and $0\log 0$ is defined by its limit, zero.

**How the equations follow**

If row $i$ reaches child $j$ and has class $c$, the product $Z_{ij}Y_{ic}$ is one. Summing over rows gives the count in that child. The inverse diagonal matrix divides every count by its child size.

$$
P_{jc}=\frac{\sum_i Z_{ij}Y_{ic}}{\sum_i Z_{ij}},\qquad G_j=\sum_c P_{jc}(1-P_{jc}).\tag{1}
$$

The second sum is the probability that two independent draws from this child have different labels. Since $\sum_c P_{jc}=1$, it reduces to $1-\sum_c P_{jc}^2$. A random row reaches child $j$ with probability $s_j/n$, explaining the size-weighted average.

**Matrix form**

$$
N=Z^\top Y,\qquad s=N\mathbf1_K,\qquad P=\operatorname{diag}(s)^{-1}N\tag{2}
$$

$$
G_j=1-\sum_c P_{jc}^2,\qquad \Delta G=G_{\rm parent}-\frac{s^\top G}{n}\tag{3}
$$

For a pure child, the class probability vector contains a single 1, so $G_j=0$. For a 50–50 binary child, $G_j=1-0.5^2-0.5^2=0.5$.

**Optimization / Update Rule:** Recompute counts at each node, choose the best eligible question and recurse. The example is binary CART. ID3 traditionally uses multiway categorical splits.

**Worked example**

$$
N=\begin{bmatrix}4&0\\2&4\end{bmatrix},\quad s=\begin{bmatrix}4\\6\end{bmatrix},\quad P=\begin{bmatrix}1&0\\1/3&2/3\end{bmatrix}\tag{4}
$$

$$
\Delta G=0.48-\tfrac1{10}\begin{bmatrix}4&6\end{bmatrix}\begin{bmatrix}0\\4/9\end{bmatrix}=\tfrac{16}{75}\tag{5}
$$

The columns are late and on time. The parent has proportions 0.6 and 0.4. The first child is pure and the second is mixed. CART can use this Gini decrease. ID3 uses entropy reduction, while C4.5 also accounts for the information spent identifying a branch.

**Trace one matrix entry**

![Normalize the two child count rows. Inverse sizes (2 by 2) times Label counts (2 by 2) gives Probabilities (2 by 2). Row 2, column 1 gives 1/3.](../diagrams/matrix/24_decision_trees.svg)

The second child contains two late orders out of six. Its other probability is 2/3, so the row sums to one.

**Key Assumptions:** Each branch needs enough observations. A few axis-aligned questions should separate labels well.

#### Further analysis

**When does splitting a mixed node give no Gini gain?**

Let the left child contain fraction p of the node. Express the Gini reduction using only p and the child class distributions. Characterize equality for two nonempty children.

<details>
<summary>Worked argument</summary>

Write $u,v$ for the two class proportion vectors. The parent proportions are $pu+(1-p)v$ and Gini impurity is $G(u)=1-u^\top u$. Expanding the parent square yields

$$
G(pu+(1-p)v)-pG(u)-(1-p)G(v)=p(1-p)\|u-v\|^2.\tag{6}
$$

When $0<p<1$ the gain is zero exactly when the two children have identical proportions. Even a large difference contributes little if one child has negligible weight.

</details>

[Full lecture and related problem](../lectures/24_decision_trees.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| max_depth | Path length | Misses interactions | Fits exceptions |
| min_samples_leaf | Minimum support | Unstable leaves | Cannot isolate small groups |

**Strengths (Pros):**

- Readable small trees
- Learns interactions

**Weaknesses (Cons):**

- Unstable splits
- Axis-aligned staircases

**Time & Space Complexity:** For $d$ features, $N$ total rows and depth $D$, sorting anew per node costs at most $O(dND\log N)$ time for fixed class count. Store $O(Nd+MK)$ with $M$ nodes. Prediction takes $O(D+K)$ time and $O(K)$ output space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Inspect leaf sizes and the train-validation gap as depth rises. Look at the first split for a leaked label.

**Before the experiment.** Search all distinct queue thresholds for a small binary dataset. Which rows determine the winning split?

**Practice:** [Open the Colab notebook](../notebooks/24_decision_trees.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** A pure training leaf with one observation is weak evidence for a certain prediction.
- **Related Topics:** [Regression Trees](25_regression_trees.md) · [Pruning Techniques](26_pruning.md) · [Random Forests](28_random_forests.md)

#### Problems

1. Why weight child impurities by the number of rows?
2. Let the left child contain fraction p of the node. Express the Gini reduction using only p and the child class distributions. Characterize equality for two nonempty children.
3. Use a three-class table with unequal child sizes. Compute the weighted impurity reduction directly and by the distance identity.

<details>
<summary>Check your reasoning</summary>

The quantity being estimated is the expected impurity of the child reached by a random row. An unweighted average would give a tiny leaf as much influence as a large one.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/24_decision_trees.ipynb)

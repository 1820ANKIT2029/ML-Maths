# 03.5d · Extra Trees (Extremely Randomized Trees)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/27_extra_trees.md) · [Worked matrix example](../lectures/27_extra_trees.md#worked-matrix-example) · [Colab notebook](../notebooks/27_extra_trees.ipynb)

### 1. The Big Picture (What & Why)

**Why might deliberately random thresholds help an ensemble?**

- **What is it?** Extra Trees builds many trees using randomly proposed cutoffs. Each node chooses the best of its proposals, and the trees combine their predictions.
- **Why do we use it?** Many optimized trees repeat the same strong split. Random thresholds introduce diversity and reduce search work.
- **Real-World Analogy:** Several surveyors each propose different dividing lines and keep their best proposal.
- **Best Used For:** Large numeric tables with nonlinear interactions and noisy features, such as sensor-based classification.

### 2. How It Works (Intuition & Algorithm)

1. Select a random feature subset at each node.
2. Draw thresholds within feature ranges and score valid candidates by impurity reduction.
3. Grow independent randomized trees and average their leaf probabilities.

### 3. Visual / Diagram

```text
node -> feature A, random cut 2.1 -> gain 0.08
     -> feature B, random cut 4.6 -> gain 0.17 -> split B
repeat across trees -> average probabilities
```

![When labels are 0, 0, 1, 1 at positions 0, 1, 2, 3, a cut at 0.6 leaves a mixed child and a cut at 1.5 makes two pure children.](../diagrams/27_extra_trees.svg)

*Any cut from 1 up to but excluding 2 separates the labels perfectly. Under a uniform draw on the full range, this interval has probability one third.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $x_{i,f_j},\ t_j,\ u_j$ | $1$ | Feature chosen for question $j$ on observation $i$, proposed threshold and random fraction of that feature's observed range. |
| $B,\ Y$ | $n\times m,\ n\times K$ | Left-child indicators for $m$ candidate questions at a node of size $n$, and one-hot labels for $K$ classes. |
| $N_L,\ N_R$ | $m\times K$ | Left and right label counts for each proposal. $\mathbf1_m$ repeats the parent counts for every question. |
| $n_L,\ n_R$ | $1$ | Child sizes for one proposed split. $G_P,G_L,G_R$ are Gini impurities of parent, left and right. |
| $p_{tc},\ B_{\rm trees}$ | $1$ | Class $c$ fraction returned by tree $t$ and the number of trees in the ensemble. |

**Model / Hypothesis Equation (Normal Form):** $\hat p_c(x)=B_{\rm trees}^{-1}\sum_t p_{tc}(x)$ averages class $c$ fractions over trees. Below $B$ represents candidate decisions within one tree.

**Loss / Objective Function:** For candidate $j$ on feature $f_j$ with threshold $t_j$, maximize $G_P-(n_LG_L+n_RG_R)/n$. Here $G=1-\sum_c p_c^2$ is Gini impurity for parent P or children L and R of sizes $n_L,n_R$.

**How the equations follow**

Set $B_{ij}=1$ if $x_{i,f_j}\le t_j$ and zero otherwise. A row can satisfy several different questions. Each column describes a competing split of the same parent.

$$
(N_L)_{jc}=\sum_i B_{ij}Y_{ic},\qquad(N_R)_{jc}=\sum_iY_{ic}-(N_L)_{jc}.\tag{1}
$$

Normalize each count row by the child size to compute its class proportions. Use these in the impurity objective and keep the largest gain among valid cuts. The random part proposes thresholds. Labels still decide which proposal wins.

**Matrix form**

$$
t_j=\min_i x_{i,f_j}+u_j(\max_i x_{i,f_j}-\min_i x_{i,f_j}),\quad u_j\sim U[0,1)\tag{2}
$$

$$
N_L=B^\top Y,\qquad N_R=\mathbf1_m(\mathbf1_n^\top Y)-N_L\tag{3}
$$

Each column of $B$ is a separate left-or-right decision for every row. Subtracting the left counts from the parent totals gives the right counts without a second scan.

**Optimization / Update Rule:** Each $u_j$ is uniform on $[0,1)$, so it proposes a cut anywhere in the observed range of feature $f_j$. Count labels and keep the highest valid gain. The quick fit uses the entire training set for each tree.

**Worked example**

$$
B=\begin{bmatrix}1&1\\0&1\\0&0\\0&0\end{bmatrix},\qquad Y=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}\tag{4}
$$

$$
N_L=\begin{bmatrix}1&0\\2&0\end{bmatrix},\quad
N_R=\begin{bmatrix}1&2\\0&2\end{bmatrix}\tag{5}
$$

For inputs 0, 1, 2, 3 the candidate thresholds are 0.6 and 1.5. The first leaves a mixed right child, so its gain is $1/2-(3/4)(4/9)=1/6$. The second gives two pure children and a gain of $1/2$. Select the second.

**Trace one matrix entry**

![Compare the left children of two questions. Question mask Bᵀ (2 by 4) times One-hot labels (4 by 2) gives Left counts (2 by 2). Row 2, column 1 gives 2.](../diagrams/matrix/27_extra_trees.svg)

Question two sends both class-zero examples to the left. The right counts follow by subtracting from the parent counts.

**Key Assumptions:** Diverse splits should retain useful signal. A feature requiring one precise cut can need many trees.

#### Further analysis

**Which split is most likely under a random threshold?**

Suppose one feature takes values 0, 1, 2 and 10. A threshold is drawn uniformly between the minimum and maximum. Find the probability of each distinct partition.

<details>
<summary>Worked argument</summary>

Let $x_{(j)}$ be the sorted distinct feature values. Exactly $j$ values go left when a continuous uniform threshold $T$ falls in the gap after $x_{(j)}$. Thus

$$
P(\#\text{ left}=j)=\frac{x_{(j+1)}-x_{(j)}}{x_{(n)}-x_{(1)}}.\tag{6}
$$

The probabilities are .1, .1 and .8. Exhaustive search would consider the same three partitions after any strictly increasing transformation. Random threshold sampling can change their probabilities because gap lengths change.

</details>

[Full lecture and related problem](../lectures/27_extra_trees.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| max_features | Candidates per node | Weak splits | Trees more similar |
| n_estimators | Tree count | Noisy average | Higher memory and latency |

**Strengths (Pros):**

- Avoids exhaustive threshold search
- Parallel fits

**Weaknesses (Cons):**

- Random cuts can increase bias
- Large models

**Time & Space Complexity:** For $T$ trees of depth at most $D$ testing $m$ features, typical scanning costs $O(TmnD)$ time with $O(Tn)$ nodes for binary classification. Predict in $O(TD)$ time and constant streaming workspace.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Compare validation accuracy across random seeds and with a random forest using the same number of trees.

**Before the experiment.** On the four-row example, which fractions of the input range propose the most informative partition?

**Practice:** [Open the Colab notebook](../notebooks/27_extra_trees.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Random thresholds still compete on gain. Extra Trees does not require bootstrap sampling.
- **Related Topics:** [Random Forests](28_random_forests.md) · [Bagging (Bootstrap Aggregating)](29_bagging.md) · [Decision Trees (ID3, C4.5, CART)](24_decision_trees.md)

#### Problems

1. Does drawing thresholds randomly mean the chosen split ignores the labels?
2. Suppose one feature takes values 0, 1, 2 and 10. A threshold is drawn uniformly between the minimum and maximum. Find the probability of each distinct partition.
3. Draw thresholds and compare observed split frequencies with the interval lengths. Repeat after a monotone square-root transformation.

<details>
<summary>Check your reasoning</summary>

No. Randomness generates the candidates. Their class-count matrices determine their scores.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/27_extra_trees.ipynb)

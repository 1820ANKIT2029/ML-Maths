# 03.6c · Pasting

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/30_pasting.md) · [Worked matrix example](../lectures/30_pasting.md#worked-matrix-example) · [Colab notebook](../notebooks/30_pasting.ipynb)

### 1. The Big Picture (What & Why)

**How does sampling without replacement change overlap between trees?**

- **What is it?** Pasting trains each learner on a subset drawn without replacement. Different learners can still share rows.
- **Why do we use it?** Bootstrap draws spend some slots on duplicates. Sampling without replacement gives each learner a fixed number of distinct records.
- **Real-World Analogy:** Give each reviewer a different set of files with no repeats inside a packet.
- **Best Used For:** Large independent tables where fitting on smaller subsets saves time and memory per learner.

### 2. How It Works (Intuition & Algorithm)

1. Choose a subset size smaller than the dataset.
2. Sample distinct rows separately for each fit and train the base estimator.
3. Combine outputs on the same new query.

### 3. Visual / Diagram

```text
pool A B C D E
fit 1 [A B D] --+
fit 2 [B C E] --+-> average    shared row: B
```

![Three subsets of size three are drawn from rows 0 to 5. A and B share rows 0 and 2, while C is disjoint from A.](../diagrams/30_pasting.svg)

*Each learner sees three distinct rows. Learners A and B share two of them even though each draw is without replacement.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Learners are indexed by $a,b$. The index $i$ identifies one of the original $n$ examples.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $n,\ m,\ B$ | $1$ | Total rows, distinct rows sampled per learner and number of learners. |
| $C$ | $n\times B$ | Binary membership. $C_{ib}=1$ if training row $i$ is used by learner $b$, otherwise zero. |
| $G$ | $B\times B$ | Overlap matrix. $G_{ab}$ counts the rows common to learners $a$ and $b$. |
| $f_b,\ \ell$ | $\text{functions}$ | Fitted base predictor and loss comparing its output with the observed target. |
| $\mathbf1_n,\ \mathbf1_B$ | $n\times1,\ B\times1$ | Ones vectors used to count the selected rows in each subset. |

**Model / Hypothesis Equation (Normal Form):** $\hat f(x)=B^{-1}\sum_b f_b(x)$, where learner $b$ sees a subset of size $m$.

**Loss / Objective Function:** Each learner fits empirical loss $m^{-1}\sum_i C_{ib}\ell(y_i,f_b(x_i))$ for task loss $\ell$. Membership is binary.

**How the equations follow**

Within a sample, no row can occur twice. This gives $C_{ib}^2=C_{ib}$, so each diagonal element of $G$ equals $m$. For two different learners, a row contributes one only when both include it.

$$
G_{ab}=\sum_{i=1}^n C_{ia}C_{ib},\qquad P(C_{ia}=1)=m/n.\tag{1}
$$

When learners draw subsets independently, a given row appears in both with probability $(m/n)^2$. Summing these probabilities gives expected overlap $m^2/n$. Thus increasing subset size improves per-learner coverage but also increases data shared by the learners.

**Matrix form**

$$
C^\top\mathbf1_n=m\mathbf1_B,\qquad G=C^\top C\tag{2}
$$

$$
E[G_{ab}]=\sum_{i=1}^nP(C_{ia}=C_{ib}=1)=m^2/n\quad(a\ne b)\tag{3}
$$

**Optimization / Update Rule:** Draw a fresh subset and fit independently. Use the overlap identity above to anticipate how often learners see the same data.

**Worked example**

$$
C=\begin{bmatrix}1&1&0\\1&0&0\\1&1&0\\0&0&1\\0&1&1\\0&0&1\end{bmatrix},\qquad G=\begin{bmatrix}3&2&0\\2&3&1\\0&1&3\end{bmatrix}\tag{4}
$$

Columns A and B share rows 0 and 2. A and C share none. For independent uniform three-row draws from six rows the expected overlap is $9/6=1.5$, although the realized overlap is always an integer.

**Trace one matrix entry**

![Count the overlap between A and B. Membership of A (1 by 6) times Membership of B (6 by 1) gives Shared rows (1 by 1). Row 1, column 1 gives 2.](../diagrams/matrix/30_pasting.svg)

The first and third products equal one. They correspond to rows 0 and 2 in the sample IDs.

**Key Assumptions:** Subsets need enough examples from each important group. Independent subset draws can overlap.

#### Further analysis

**How much randomness remains when we train on most rows?**

Derive the variance of the sample mean under sampling without replacement. Compare a three-row subset of four records with three draws with replacement.

<details>
<summary>Worked argument</summary>

For a fixed population of $n>1$ values with variance $v$ using divisor $n$, let $Y_i$ be the value in position $i$ of a uniform random permutation. Their sum is fixed. Exchangeability gives common pairwise covariance $c$ satisfying $0=nv+n(n-1)c$, hence $c=-v/(n-1)$. For a prefix of size $m$,

$$
\operatorname{Var}(\bar Y_m)=\frac{mv+m(m-1)c}{m^2}=\frac{v}{m}\frac{n-m}{n-1}.\tag{5}
$$

For $m=3,n=4$ the variance is a third of the with-replacement value. At full size there is no variation from row selection. The formula applies to the mean, while nonlinear learners have their own sensitivity to subsets.

</details>

[Full lecture and related problem](../lectures/30_pasting.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| max_samples | Subset fraction | Rare classes disappear | Little diversity |
| n_estimators | Subset count | Patchy coverage | Excess scoring cost |

**Strengths (Pros):**

- Distinct rows per fit
- Controls per-fit data size

**Weaknesses (Cons):**

- Weak small subsets
- Large subsets overlap heavily

**Time & Space Complexity:** For base fit time $T(m)$, size $S(m)$ and query time $P$, training takes $O(BT(m))$ plus sampling and stores $O(BS(m))$ model values. Scoring takes $O(BP)$ time with a streaming mean.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Compare validation accuracy across subset fractions. Check per-learner class frequencies and overlap.

**Before the experiment.** For six rows, how does subset size change the expected shared fraction and the chance of missing one rare positive?

**Practice:** [Open the Colab notebook](../notebooks/30_pasting.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Without replacement applies within each draw. Forcing disjoint subsets across learners changes the method.
- **Related Topics:** [Bagging (Bootstrap Aggregating)](29_bagging.md) · [Random Forests](28_random_forests.md) · [Voting Classifiers](32_voting.md)

#### Problems

1. What changes at $m=n$?
2. Derive the variance of the sample mean under sampling without replacement. Compare a three-row subset of four records with three draws with replacement.
3. Enumerate all subsets and all ordered independent draws. Verify the finite-population correction using population variance.

<details>
<summary>Check your reasoning</summary>

Every entry in $C$ becomes one. All subsets coincide, so a deterministic learner gets no diversity from the sampling step.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/30_pasting.ipynb)

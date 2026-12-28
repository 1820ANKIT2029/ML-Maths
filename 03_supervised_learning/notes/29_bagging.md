# 03.6b · Bagging (Bootstrap Aggregating)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/29_bagging.md) · [Worked matrix example](../lectures/29_bagging.md#worked-matrix-example) · [Colab notebook](../notebooks/29_bagging.ipynb)

### 1. The Big Picture (What & Why)

**How much of a dataset does a bootstrap tree actually see?**

- **What is it?** Bagging fits several models on samples drawn with replacement, so some rows can appear multiple times. It combines the models' predictions.
- **Why do we use it?** An unstable learner changes sharply under resampling. Averaging over resampled fits reduces sensitivity to a particular sample.
- **Real-World Analogy:** Ask several panels to estimate a value after each panel draws records from a hat with replacement.
- **Best Used For:** Unstable base learners, especially deep trees on independent tabular observations.

### 2. How It Works (Intuition & Algorithm)

1. Draw training indices with replacement for each learner.
2. Fit each model independently, retaining which rows were omitted.
3. Average predictions on new data. For a training-row check, use only models that omitted it.

### 3. Visual / Diagram

```text
rows A B C D -> [A A B D] -> model 1 (C omitted)
             -> [B C C A] -> model 2 (D omitted)
new row -> average both  |  row C check -> model 1
```

![Bootstrap samples A and C omit row 2. Sample B includes it twice. Only A and C can contribute to its out-of-bag prediction.](../diagrams/29_bagging.svg)

*Repeated IDs show sampling with replacement. For row 2, use predictions from A and C only. A different row will have a different set of eligible trees.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $C,\ M$ | $n\times B$ | Number of times each of $n$ training rows appears in each of $B$ bootstrap draws, and mask $M_{ib}=\mathbf1[C_{ib}=0]$ of omissions. |
| $F,\ f_b$ | $n\times B,\ \text{function}$ | Predictions $F_{ib}=f_b(x_i)$ of learner $b$ for original row $i$. |
| $s,\ \hat y^{\rm OOB}$ | $n\times1$ | Eligible learner counts and out-of-bag predictions where at least one learner omitted the row. |
| $\mathbf1_B,\ \odot$ | $B\times1,\ \text{operation}$ | A column of ones sums across learners after entrywise masking. |

**Model / Hypothesis Equation (Normal Form):** $\hat f(x)=B^{-1}\sum_b f_b(x)$ averages scalar predictions or class probabilities. OOB means out of bag.

**Loss / Objective Function:** Each fit minimizes or approximates its own bootstrap risk $n^{-1}\sum_i C_{ib}\ell(y_i,f_b(x_i))$, with task loss $\ell$ and multiplicity $C_{ib}$.

**How the equations follow**

A bootstrap draw contains $n$ independent selections with replacement. A particular row is missed once with probability $1-1/n$. Missing it on every selection gives $(1-1/n)^n$. Only models trained on such draws provide an out-of-bag prediction for this row.

$$
\hat y_i^{\rm OOB}=\frac{\sum_{b=1}^B M_{ib}f_b(x_i)}{\sum_{b=1}^B M_{ib}}.\tag{1}
$$

The numerator removes in-sample predictions. The denominator counts the survivors. Dividing by $B$ instead would silently treat excluded predictions as zeros. For a new query every learner can contribute.

**Matrix form**

$$
s=M\mathbf1_B,\qquad \hat y_i^{\rm OOB}=\frac{[(M\odot F)\mathbf1_B]_i}{s_i}\quad(s_i>0)\tag{2}
$$

An ordinary mean would use every prediction in a row of $F$. The mask deletes predictions from trees that trained on that observation, so the denominator must count only the remaining trees.

**Optimization / Update Rule:** Resample and refit independently. The entrywise product $M\odot F$ selects held-out predictions. A row is omitted with probability $(1-1/n)^n$, near 37% for large $n$.

**Worked example**

$$
C=\begin{bmatrix}2&0&1\\1&1&2\\0&2&0\\1&1&1\end{bmatrix},\quad M=\begin{bmatrix}0&1&0\\0&0&0\\1&0&1\\0&0&0\end{bmatrix}\tag{3}
$$

$$
\hat y_2^{\rm OOB}=\tfrac12\begin{bmatrix}1&0&1\end{bmatrix}\begin{bmatrix}3\\9\\5\end{bmatrix}=4\tag{4}
$$

Here subscripts are sale IDs 0 through 3, so ID 2 is the third row. Columns identify learners A through C. Row 2 occurs twice in B, so ignore its prediction of 9. A and C omit the row. For a genuinely new input average all three learners.

**Trace one matrix entry**

![Count eligible predictions for every original row. Omission mask M (4 by 3) times Ones (3 by 1) gives Eligible trees (4 by 1). Row 3, column 1 gives 2.](../diagrams/matrix/29_bagging.svg)

The third matrix row corresponds to sale ID 2 because the sale IDs start at zero. Its two eligible predictions are averaged, while rows with a zero count need a separate policy.

**Key Assumptions:** Rows should be exchangeable. The base method must vary enough for averaging to help.

#### Further analysis

**Why does bagging sometimes leave a predictor unchanged?**

Prove that the average of all bootstrap sample means equals the original mean. Does the same argument apply to the sample maximum?

<details>
<summary>Worked argument</summary>

Write $C_i$ for the multiplicity of training row $i$ among $n$ draws with replacement. Conditional on the data, each count has expectation $n(1/n)=1$. Hence

$$
E_*\left[\frac1n\sum_i C_i y_i\right]=\frac1n\sum_i y_i.\tag{5}
$$

The star denotes expectation over resampling alone. For $n>1$ a unique maximum can be absent with probability $(1-1/n)^n$. The resampled maximum cannot exceed the original and is sometimes strictly smaller, so its average falls below the original maximum.

</details>

[Full lecture and related problem](../lectures/29_bagging.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| n_estimators | Bootstrap count | Few OOB votes | High inference cost |
| max_samples | Draw size | Weak learners | Less OOB coverage per fit |

**Strengths (Pros):**

- Parallel training
- Internal OOB estimates

**Weaknesses (Cons):**

- Limited gain for stable models
- Multiple model copies

**Time & Space Complexity:** With base fit cost $T(n)$, model size $S(n)$ and per-query cost $P$, budget $O(B(T(n)+n))$ time plus any row-copying costs and $O(BS(n))$ model space. Score in $O(BP)$ time with one running sum.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Compare out-of-bag and held-out accuracy. Check for rows with few out-of-bag votes before trusting the estimate.

**Before the experiment.** Count how often a sample of four draws contains just one, two, three or all four unique rows.

**Practice:** [Open the Colab notebook](../notebooks/29_bagging.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** A bootstrap sample of size n typically includes only about 63% distinct rows.
- **Related Topics:** [Pasting](30_pasting.md) · [Random Forests](28_random_forests.md) · [Extra Trees (Extremely Randomized Trees)](27_extra_trees.md)

#### Problems

1. Why are some entries of the out-of-bag prediction vector missing?
2. Prove that the average of all bootstrap sample means equals the original mean. Does the same argument apply to the sample maximum?
3. Enumerate all size-three ordered resamples of 1, 2 and 9. Compare the average bootstrap mean and maximum with the original statistics.

<details>
<summary>Check your reasoning</summary>

Rows 1 and 3 appeared in every draw. Their denominators are zero. More draws generally reduce this problem, and independent validation remains useful.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/29_bagging.ipynb)

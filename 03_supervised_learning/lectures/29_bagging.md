# 03.6b · Bagging (Bootstrap Aggregating)

**Module 03** · Supervised Learning · Syllabus 6b · [Open the notebook](../notebooks/29_bagging.ipynb)  
**Prerequisite** · [Regression Trees](25_regression_trees.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#a-bootstrap-sample-is-a-row-selection-matrix) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Bagging averages models fitted to bootstrap samples. A row left out of a draw can be used to check the corresponding model on an observation it never trained on.

**How much of a dataset does a bootstrap tree actually see?**

![Bootstrap samples A and C omit row 2. Sample B includes it twice. Only A and C can contribute to its out-of-bag prediction.](../diagrams/29_bagging.svg)

*Repeated IDs show sampling with replacement. For row 2, use predictions from A and C only. A different row will have a different set of eligible trees.*

## Learn from several resampled versions of the data

Imagine fitting a regression tree to a small set of home sales. One unusual sale may change a threshold and alter many predictions. Bootstrap aggregating, or bagging, approximates how the fitted model changes under resampling and averages the resulting predictions.

### Draw rows, including repeats

Label four sales 0 through 3. Draw four times from the full set, returning each selection before drawing again.

| Draw | Training indices | Rows available for an out-of-bag prediction |
|---|---|---|
| A | 0, 0, 1, 3 | 2 |
| B | 1, 2, 2, 3 | 0 |
| C | 3, 0, 1, 1 | 2 |

The first tree sees sale 0 twice. In a mean calculation that sale contributes twice the weight. For a new sale average all three tree predictions. To estimate the prediction error on sale 2, use only A and C. The set of eligible trees differs by training row.

### Why the average can improve squared error

For predictions $f_b$ with average $\bar f$, expand $y-f_b=(y-\bar f)+(\bar f-f_b)$. The cross terms sum to zero because $\sum_b(f_b-\bar f)=0$.

$$
\frac1B\sum_b(y-f_b)^2=(y-\bar f)^2+\frac1B\sum_b(f_b-\bar f)^2.\tag{1}
$$

The improvement over the average individual squared error is exactly the prediction disagreement. This does not guarantee improvement over the best member or over a model fitted to all unique rows. A stable learner with nearly identical predictions gains little.

## Matrix form

For $n$ rows and $B$ learners, let $C_{ib}$ count occurrences of row $i$ in sample $b$. A standard bootstrap column sums to $n$. Let $M=\mathbf1[C=0]$ and let $F_{ib}$ be learner $b$'s fitted prediction on original row $i$.

$$
s=M\mathbf1_B,\qquad \hat y_i^{\rm OOB}=\frac{[(M\odot F)\mathbf1_B]_i}{s_i}\quad(s_i>0)\tag{2}
$$

An ordinary mean would use every prediction in a row of $F$. The mask deletes predictions from trees that trained on that observation, so the denominator must count only the remaining trees.

### Count the distinct rows in a bootstrap sample

Draw $n$ indices independently with replacement. A specific row is missed on one draw with probability $1-1/n$.

Multiply across draws.

Taking logs gives $n\log(1-1/n)\to-1$. Summing inclusion indicators yields $n[1-(1-1/n)^n]$ expected distinct rows. Fit a learner on each resample and average predictions.

For a row's out-of-bag estimate, average only learners that missed it. This helps most when the base estimator changes substantially across samples.

$$
P(i\text{ omitted})=(1-1/n)^n\longrightarrow e^{-1}\tag{3}
$$

## Worked matrix example

$$
C=\begin{bmatrix}2&0&1\\1&1&2\\0&2&0\\1&1&1\end{bmatrix},\quad M=\begin{bmatrix}0&1&0\\0&0&0\\1&0&1\\0&0&0\end{bmatrix}\tag{4}
$$

$$
\hat y_2^{\rm OOB}=\tfrac12\begin{bmatrix}1&0&1\end{bmatrix}\begin{bmatrix}3\\9\\5\end{bmatrix}=4\tag{5}
$$

Rows are numbered 0 through 3, columns A through C. Row 2 occurs twice in B, so ignore its prediction of 9. A and C omit the row. For a genuinely new input average all three learners.

### How often is an observation omitted?

For four rows the omission probability is $(3/4)^4=81/256$ and the expected distinct count is $4(175/256)=175/64$. A draw $(0,0,1,3)$ omits row 2. If two trees that omit it predict 3 and 5, its out-of-bag prediction is 4.

## A bootstrap sample is a row-selection matrix

For one learner let $R$ be an $n\times n$ matrix whose $j$th row is the one-hot vector selecting the original observation at draw $j$. The bootstrap features and targets are $RX$ and $Ry$. A repeated observation means two rows of $R$ are identical. For the draw $(0,0,1,3)$, using the original row IDs starting at zero,

$$
R=\begin{bmatrix}1&0&0&0\\1&0&0&0\\0&1&0&0\\0&0&0&1\end{bmatrix},
\qquad R^\top R=\operatorname{diag}(2,1,0,1).\tag{6}
$$

Apply this identity to a least-squares learner. Its loss on the resampled data is

$$
\|Ry-RXw\|^2=(y-Xw)^\top R^\top R(y-Xw)
=\sum_i c_i(y_i-x_i^\top w)^2.\tag{7}
$$

The multiplicities $c$ become observation weights. In particular, row 2 has weight zero, which is why this learner can contribute an out-of-bag prediction for row 2. Any preprocessing that uses labels or estimates statistics from the full dataset can still compromise that check.

For $B$ independent draws, the number of eligible predictions for a fixed row has a binomial distribution with probability $(1-1/n)^n$ per draw. When $n=4$ and $B=3$, its expectation is $243/256$, less than one. Missing out-of-bag estimates are unsurprising in a forest this small.

### Trace one matrix entry

![Count eligible predictions for every original row. Omission mask M (4 by 3) times Ones (3 by 1) gives Eligible trees (4 by 1). Row 3, column 1 gives 2.](../diagrams/matrix/29_bagging.svg)

The third matrix row corresponds to sale ID 2 because the sale IDs start at zero. Its two eligible predictions are averaged, while rows with a zero count need a separate policy.

## Further analysis

**Why does bagging sometimes leave a predictor unchanged?**

Prove that the average of all bootstrap sample means equals the original mean. Does the same argument apply to the sample maximum?

Write $C_i$ for the multiplicity of training row $i$ among $n$ draws with replacement. Conditional on the data, each count has expectation $n(1/n)=1$. Hence

$$
E_*\left[\frac1n\sum_i C_i y_i\right]=\frac1n\sum_i y_i.\tag{8}
$$

The star denotes expectation over resampling alone. For $n>1$ a unique maximum can be absent with probability $(1-1/n)^n$. The resampled maximum cannot exceed the original and is sometimes strictly smaller, so its average falls below the original maximum.

**Implementation problem.** Enumerate all size-three ordered resamples of 1, 2 and 9. Compare the average bootstrap mean and maximum with the original statistics.

[Companion problem set](../notebooks/29_bagging.ipynb) · [Study note](../notes/29_bagging.md#problems)

**Connection to [Pasting](30_pasting.md).** How does forbidding repeated rows affect the variance of a subsample mean?

## Quick revision

**What to remember.** Bootstrap samples omit a substantial fraction of rows. Averaging can stabilize a variable base learner.

**Recall.** Why are some entries of the out-of-bag prediction vector missing?

<details>
<summary>Check your answer</summary>

Rows 1 and 3 appeared in every draw. Their denominators are zero. More draws generally reduce this problem, and independent validation remains useful.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/29_bagging.ipynb)

## Notebook experiment

Count how often a sample of four draws contains just one, two, three or all four unique rows.

<details>
<summary>How to interpret the experiment</summary>

Only 24 of the 256 ordered draws contain every row exactly once. Those are the permutations of the four rows. The common large-sample approximation of 63.2% unique rows is only a limit.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

Keep the selected columns in their original units. Estimate resampled trees and leaf values using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Compare the jaggedness of predictions as you average more resampled trees.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider averages of predictors fitted to bootstrap samples. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

For $B$ learners with fit time $T(n)$ and size $S(n)$ budget $O(BT(n)+Bn)$ time and $O(BS(n))$ model storage. Small ensembles may leave rows without out-of-bag predictions. Use fold evaluation for preprocessing learned on all rows of a bootstrap pool.

## Check your understanding

1. Derive the probability that a row has no out-of-bag prediction after B independent trees.
2. Count distinct rows per bootstrap sample and compare with the theoretical expectation. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

A row appears at least once in a particular bootstrap sample with probability $1-(1-1/n)^n$. It must appear in every sample to have no out-of-bag prediction, giving $[1-(1-1/n)^n]^B$.

</details>

[Compare with Pasting](30_pasting.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

# 03.5b · Regression Trees

**Module 03** · Supervised Learning · Syllabus 5b · [Open the notebook](../notebooks/25_regression_trees.ipynb)  
**Prerequisite** · [Decision Trees (ID3, C4.5, CART)](24_decision_trees.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#a-fitted-partition-is-a-projection-onto-leaf-averages) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

A regression tree predicts a constant in each leaf. Once the partition is fixed, fitting those constants by squared loss is a least-squares problem with one indicator column per leaf.

**Where should a staircase approximation place its first step?**

![A cut at 2.5 changes the single prediction of 5 into 2 for the left pair and 8 for the right pair. Observations are 1, 3, 7 and 9.](../diagrams/25_regression_trees.svg)

*The two new predictions leave four residuals of magnitude 1. The total squared error falls from 40 to 4.*

## Approximate a response by local constants

Suppose a factory offers different turnaround times for small, medium and large orders. A regression tree can learn quantity thresholds and a representative time for each range. In one dimension the prediction looks like a staircase. With several features a path defines a region by intersecting conditions.

### Start with the best constant

Consider a leaf containing responses $(1,3,7,9)$. Predicting one number $t$ gives error

$$
(1-t)^2+(3-t)^2+(7-t)^2+(9-t)^2=4t^2-40t+140=4(t-5)^2+40.\tag{1}
$$

So the best constant is 5 and even that constant leaves squared error 40. A split is useful if allowing two different constants recovers enough of that error.

### How to scan thresholds efficiently

After sorting by a feature, a threshold between adjacent distinct inputs creates a prefix and suffix. For any group of $m$ targets, store $S=\sum y_i$ and $Q=\sum y_i^2$. Its minimum squared error is

$$
\sum_i(y_i-S/m)^2=Q-2S^2/m+S^2/m=Q-S^2/m.\tag{2}
$$

Moving a row from right to left updates both groups using its value and square. This avoids recomputing a mean and all residuals from scratch at every cut. The next derivation explains why two well-separated means still need sufficiently large child groups. A prediction beyond the largest observed input stays at the last leaf mean, so a tree alone will not continue an increasing trend.

## Matrix form

Let $Z\in\{0,1\}^{n\times L}$ route each row to one of $L$ nonempty leaves. Let $w\in\mathbb R^L$ contain leaf predictions. The columns of $Z$ have disjoint support, so $Z^\top Z$ is diagonal with the leaf counts.

$$
\hat y=Zw,\quad \min_w\|y-Zw\|^2\quad\Longrightarrow\quad Z^\top Z w=Z^\top y\tag{3}
$$

The $j$th normal equation is $n_jw_j=\sum_{i\in j}y_i$. This is why minimizing squared error gives the average in a leaf, even when other leaves have different sizes.

### Derive the reduction in squared error

A leaf with prediction $t$ incurs $\sum(y_i-t)^2$. Its derivative $2nt-2\sum y_i$ vanishes at $\bar y$.

Within child $b$ write $y_i-\bar y=(y_i-\bar y_b)+(\bar y_b-\bar y)$. The cross term vanishes after summing. Parent error minus child errors therefore equals $\sum_b n_b(\bar y_b-\bar y)^2$.

Substitute $\bar y=(n_L\bar y_L+n_R\bar y_R)/(n_L+n_R)$ to get the formula.

Both separation and child sizes matter.

$$
\Delta SSE=\frac{n_L n_R}{n_L+n_R}(\bar y_L-\bar y_R)^2\tag{4}
$$

## Worked matrix example

$$
Z=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix},\qquad y=\begin{bmatrix}1\\3\\7\\9\end{bmatrix}\tag{5}
$$

$$
\begin{bmatrix}2&0\\0&2\end{bmatrix}w=\begin{bmatrix}4\\16\end{bmatrix},\quad w=\begin{bmatrix}2\\8\end{bmatrix},\quad Zw=\begin{bmatrix}2\\2\\8\\8\end{bmatrix}\tag{6}
$$

The squared residuals sum to 4. A single leaf predicts 5 and has squared error 40. The proposed cut therefore removes 36. Searching for the split changes $Z$ itself.

### Compare the three possible cuts

With sorted inputs $1,2,3,4$ and responses $1,3,7,9$, the parent mean is 5 and squared error is $16+4+4+16=40$. A split at 2.5 gives means 2 and 8, child error 4 and improvement 36. The two edge splits each improve by $64/3$.

## A fitted partition is a projection onto leaf averages

Once the splits are fixed, the $n\times L$ routing matrix $Z$ is a design matrix with one indicator per leaf. Let $D=Z^\top Z$. Because each row lands in exactly one nonempty leaf, $D$ is diagonal and invertible. Substitute $\hat w=D^{-1}Z^\top y$ into the prediction equation.

$$
\hat y=P_Z y,\qquad P_Z=ZD^{-1}Z^\top.\tag{7}
$$

For the middle cut of the four-row example,

$$
P_Z=\frac12\begin{bmatrix}
1&1&0&0\\1&1&0&0\\0&0&1&1\\0&0&1&1
\end{bmatrix}.\tag{8}
$$

A row averages only examples in its own leaf. Applying the same averaging rule twice gives $P_Z^2=ZD^{-1}(Z^\top Z)D^{-1}Z^\top=P_Z$. The residual is orthogonal to both indicator columns. Equivalently, the residuals in each leaf sum to zero.

The minimized error is $y^\top(I-P_Z)y$. For a fixed candidate split that refines a parent partition, the improvement equals $y^\top(P_{\rm split}-P_{\rm parent})y$. It is nonnegative because setting both child means equal to the old mean is still feasible. The full training algorithm also chooses the partition from $y$, so its overall action on the targets need not be linear.

### Trace one matrix entry

![Collect target sums before computing means. Routing Zᵀ (2 by 4) times Targets y (4 by 1) gives Leaf sums (2 by 1). Row 2, column 1 gives 16.](../diagrams/matrix/25_regression_trees.svg)

Only the last two observations enter the second total. Dividing by the leaf size 2 gives the fitted value 8.

## Further analysis

**How can we score every threshold in a single scan?**

Derive the squared-error reduction from the two child counts and sums. Assume the feature is already sorted with distinct values.

For a leaf with $m$ observations, response sum $S$ and squared sum $Q$, fitting its mean gives residual sum $Q-S^2/m$. The squared sums of two children add back to the parent value and cancel.

$$
\Delta=\frac{S_L^2}{m_L}+\frac{S_R^2}{m_R}-\frac{(S_L+S_R)^2}{m_L+m_R}.\tag{9}
$$

Move one observation at a time from right to left and update just the sums and counts. After sorting, the scan is linear. For tied feature values, move the entire tied group before scoring the next threshold.

**Implementation problem.** Use cumulative sums to find the best split for responses 1, 2, 6 and 7. Verify the gains by recomputing both sample means at every candidate.

[Companion problem set](../notebooks/25_regression_trees.ipynb) · [Study note](../notes/25_regression_trees.md#problems)

**Connection to [Histogram-based Gradient Boosting](38_histogram_boosting.md).** Which running sums can be reused if all equal feature values are first combined into bins?

## Quick revision

**What to remember.** A squared-error tree predicts local averages. Its steps depend on the leaf-size constraint.

**Recall.** Why avoid adding an intercept to this full indicator matrix?

<details>
<summary>Check your answer</summary>

Each row has one active leaf, so the columns already sum to $\mathbf1_n$. An added intercept makes the coefficient representation nonunique.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/25_regression_trees.ipynb)

## Notebook experiment

Recover every split gain using cumulative sums and compare with the direct residual calculation.

<details>
<summary>How to interpret the experiment</summary>

The sums of squared target values cancel when we subtract child errors from the parent error. The best cut separates the low pair from the high pair. It removes 36 of 40 units of squared error.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

Keep the selected columns in their original units. Estimate thresholds and leaf averages using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Follow the staircase at the extremes. How much detail disappears when each leaf needs 30 rows?

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider piecewise constant responses on recursive partitions. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

Sorting $d$ features at a node costs $O(dn\log n)$ time. Prefix sums use $O(n)$ scratch per feature. Center large targets before subtracting squared sums. Tiny leaves memorize noise and constant leaves cannot extrapolate a trend.

## Check your understanding

1. Prove that absolute error makes a median an optimal leaf value.
2. Add a large outlier to a training leaf. Compare mean and median leaf predictions. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Away from sample values the derivative of total absolute error is the count below the prediction minus the count above. It changes sign at a median. If the middle two values differ for an even sample, the whole interval between them minimizes error.

</details>

[Compare with Pruning Techniques](26_pruning.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

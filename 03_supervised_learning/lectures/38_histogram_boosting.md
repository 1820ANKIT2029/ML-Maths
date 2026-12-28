# 03.6k · Histogram-based Gradient Boosting

**Module 03** · Supervised Learning · Syllabus 6k · [Open the notebook](../notebooks/38_histogram_boosting.ipynb)  
**Prerequisite** · [XGBoost](34_xgboost.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#what-information-disappears-when-rows-share-a-bin) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Histogram boosting groups feature values into ordered bins. A split can separate bins but cannot separate rows inside the same bin on that feature.

**How does binning reduce the number of candidate thresholds?**

![Three bins contain gradient totals 3, −1 and −2 and row counts 2, 1 and 1. The gains at the two candidate boundaries are 4.5 and 8/3.](../diagrams/38_histogram_boosting.svg)

*The first boundary wins. The first two rows share bin 0, so a split between those two observations is unavailable.*

## Replace many possible cuts with a short list of bin boundaries

A continuous measurement with 100,000 distinct training values permits 99,999 gaps to consider at the root. A histogram method first assigns values to ordered intervals. With 64 occupied bins there are at most 63 internal boundaries to check for that feature, ignoring missing-value routing.

The bin edges are estimated from training features. A split can send entire bins left or right. Any two rows assigned to the same bin on every feature are indistinguishable to trees that see only those bins.

### Turn rows into a histogram

For half squared error let $g_i=F_i-y_i$ and $h_i=1$. The first derivative measures signed prediction error. The second determines how much curvature a row contributes. Group them by their bin.

| Bin | Gradients | Gradient sum | Hessian sum | Cumulative pair |
|---|---|---:|---:|---|
| 0 | 2, 1 | 3 | 2 | (3, 2) |
| 1 | −1 | −1 | 1 | (2, 3) |
| 2 | −2 | −2 | 1 | (0, 4) |

At the first cut the left leaf gets an adjustment $-3/2$ and the right gets $+3/2$. Their signs are opposite because one region was overpredicted and the other underpredicted.

### What is reused across rounds?

For fixed bin edges the assignment of an input to a bin stays the same. Gradients change after every prediction update, so the bin totals must be refreshed. Increasing the number of iterations can refine the values assigned to a region. It cannot recover distinctions already lost through quantization.

## Matrix form

Let $B$ be the $n\times b$ one-hot bin matrix. Let $L_{ij}=\mathbf1[j\le i]$ for $1\le i<b$ and $1\le j\le b$. The matrix $LB^\top$ selects the left rows for each possible cut. Use half squared loss, unit row Hessians and no regularization here.

$$
[G_L,\ H_L]=LB^\top[g,\ \mathbf1_n],\quad G_R=G\mathbf1_{b-1}-G_L,\quad H_R=n\mathbf1_{b-1}-H_L\tag{1}
$$

$$
\Delta_i=\tfrac12\left(\frac{G_{L,i}^2}{H_{L,i}}+\frac{G_{R,i}^2}{H_{R,i}}-\frac{G^2}{n}\right),\quad G=\mathbf1_n^\top g\tag{2}
$$

The multiplication by $B^\top$ aggregates rows into bins. The multiplication by $L$ accumulates consecutive bins. These are different operations, and only the second depends on the order of the bins.

### Score each candidate bin boundary

Assign each feature value to a bin using cut points learned from training data. Add gradients and Hessians into bin totals. A threshold between bins sends every earlier bin left, so prefix sums give both child totals by addition and subtraction.

With unpenalized half squared error, each leaf has optimum $w=-G/H$ and cost reduction $G^2/(2H)$ when $H>0$. Subtract the parent reduction from the two child reductions. This search is exact over the chosen bin edges. All thresholds within a bin have been excluded.

$$
G_L(t)=\sum_{b\le t}G_b,\quad G_R(t)=G-G_L(t)\tag{3}
$$

## Worked matrix example

$$
B^\top=\begin{bmatrix}1&1&0&0\\0&0&1&0\\0&0&0&1\end{bmatrix},\quad g=\begin{bmatrix}2\\1\\-1\\-2\end{bmatrix}\tag{4}
$$

$$
[G_L,\ H_L]=\begin{bmatrix}1&0&0\\1&1&0\end{bmatrix}\begin{bmatrix}3&2\\-1&1\\-2&1\end{bmatrix}=\begin{bmatrix}3&2\\2&3\end{bmatrix}\tag{5}
$$

The parent gradient sum is zero. The first gain is $\tfrac12(9/2+9/2)=4.5$. The second is $\tfrac12(4/3+4)=8/3$. Split after the first bin. In code, cumulative sums replace the explicit prefix matrix.

### Compare the candidate leaf values

At the winning cut the two leaf corrections are $-3/2$ and $3/2$. At the other cut they are $-2/3$ and $2$. The largest individual correction occurs in the losing split. Gain also depends on how many rows receive each correction.

## What information disappears when rows share a bin?

Let $B$ be a one-hot bin assignment with no empty bins and $D=B^\top B$. Consider predicting the current residuals $r$ using one constant per bin. Solving the least-squares problem yields $\hat r=BD^{-1}B^\top r$.

Write $P_B=BD^{-1}B^\top$. Every stump on this binned feature assigns the same prediction to every row inside a bin. Its training prediction vector has the form $Bu$ for some bin values $u$. Decompose its squared error.

$$
\begin{aligned}
\|r-Bu\|^2
&=\|(I-P_B)r\|^2+\|P_Br-Bu\|^2,\\
B^\top(I-P_B)r&=B^\top r-DD^{-1}B^\top r=0.
\end{aligned}\tag{6}
$$

The first term is unavoidable under this representation. It remains even if a different value is allowed in every bin. For $r=(10,0,0,0)^\top$ and bin IDs $(0,0,1,2)$ the best bin predictions are $(5,5,0,0)^\top$. The unavoidable error is $5^2+(-5)^2=50$.

Additional features may separate those rows. If every binned feature agrees, however, every tree in the ensemble must send both rows down the same path. More rounds cannot distinguish them. This is the statistical cost of coarser bins.

### Trace one matrix entry

![Pool gradients before the prefix scan. Bin mask Bᵀ (3 by 4) times Gradient and Hessian (4 by 2) gives Bin totals (3 by 2). Row 1, column 1 gives 3.](../diagrams/matrix/38_histogram_boosting.svg)

The first two gradients are stored only as their sum, 3. A later threshold scan cannot retrieve the split between those rows.

## Further analysis

**Which side should receive missing observations?**

An observed left group has responses 0 and 2, a right group has 8 and 10, and one feature value is missing with response 3. Derive the cheaper default direction under squared loss.

Adding a value $y$ to a group of size $m$ and mean $u$ moves its mean by $(y-u)/(m+1)$. Write $d=(y-u)/(m+1)$. The old residuals sum to zero, so shifting their fitted mean adds $md^2$ to squared error. The new row adds $(y-u-d)^2=m^2d^2$. Summing gives

$$
\Delta\operatorname{SSE}=\frac{m}{m+1}(y-u)^2.\tag{7}
$$

The left cost increases by $8/3$ while the right increases by 24. The training procedure can store the cheaper direction for future missing inputs. Prediction then uses that stored rule without needing a future response. Multiple missing rows must be scored as a group.

**Implementation problem.** Refit both pairs of child means after trying both routes. Check the cost increments against the update identity.

[Companion problem set](../notebooks/38_histogram_boosting.ipynb) · [Study note](../notes/38_histogram_boosting.md#problems)

**Connection to [Regression Trees](25_regression_trees.md).** How would the cost increment change if the missing records formed a group with its own mean?

## Quick revision

**What to remember.** Binning limits which thresholds are available even when a model has many trees.

**Recall.** Can additional rounds recover the missing cut between the first two observations?

<details>
<summary>Check your answer</summary>

They cannot create that cut on this feature while the bin edges are fixed. Another feature could still distinguish those observations.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/38_histogram_boosting.ipynb)

## Notebook experiment

Compare the best available split for a sharp jump before and after the first two observations are merged.

<details>
<summary>How to interpret the experiment</summary>

Cutting after row one gives perfect predictions. Once the first two rows share a bin, the best available cut leaves squared error 50. The loss comes from the representation before the tree even starts to grow.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{8}
$$

Keep the selected columns in their original units. Estimate bin edges and sequential trees using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Compare the number of visible steps. More boosting rounds cannot distinguish inputs with identical bin assignments.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider additive trees over binned features. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{9}
$$

</details>

## Cost and failure modes

At a node, accumulating histograms takes $O(nd)$ time and scanning takes $O(db)$ for $b$ bins, with $O(db)$ histogram memory. Skip empty children. Few bins can erase narrow signals. Very fine bins can make estimates noisy.

## Check your understanding

1. Identify a response pattern where merging the first two samples into one bin prevents the best split.
2. Narrow the feature range containing a sharp jump. Compare low and high bin counts. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

With sorted targets $(10,0,0,0)$ the split immediately after the first sample achieves zero squared error. The first two rows share a bin, so no available threshold separates them.

</details>

[Compare with NGBoost (Natural Gradient Boosting)](39_ngboost.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

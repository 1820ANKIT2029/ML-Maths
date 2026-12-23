# 03.6i · CatBoost

**Module 03** · Supervised Learning · Syllabus 6i · [Open the notebook](../notebooks/36_catboost.ipynb)  
**Prerequisite** · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#a-triangular-matrix-shows-exactly-which-labels-are-visible) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

CatBoost can use ordered category statistics so a training row's label cannot help create its own feature. Ordered boosting also controls how earlier predictions enter gradient calculations.

**How can a rare category be useful without revealing the current row's target?**

![At the fourth position, shop A has two earlier orders with one return. Shop B is excluded and the current outcome is hidden until the statistic is computed.](../diagrams/36_catboost.svg)

*Only earlier orders from A enter the count. With a prior of 0.5 worth one order, the fourth input is (1 + 0.5) / (2 + 1) = 0.5.*

## What could the model know before seeing this label?

A shop identifier has no natural numerical order. A useful summary might be the fraction of earlier orders at that shop that were returned. If we compute a mean from every training row and give it back to those rows, each case has helped construct its own input.

For a category appearing once, the ordinary target mean equals its label exactly. A tree can learn this shortcut on the training data. At prediction time a new customer's outcome is unknown, so the shortcut disappears.

### Reveal one row at a time

Use a fixed prior $p=0.5$ worth one pseudo-observation. In a chosen permutation, read the current category, compute the summary from previous rows and only then add the current outcome to the counts.

| Position | Shop | Previous returns | Previous orders | Input statistic | Outcome revealed afterward |
|---:|---|---:|---:|---:|---:|
| 1 | A | 0 | 0 | 0.50 | 1 |
| 2 | B | 0 | 0 | 0.50 | 0 |
| 3 | A | 1 | 1 | 0.75 | 0 |
| 4 | A | 1 | 2 | 0.50 | 1 |

With $m$ previous orders, the prior receives weight $a/(m+a)$ and the observed category mean receives $m/(m+a)$. More observations reduce the prior's influence. An unseen category begins at the prior.

### Two uses of ordering

The table illustrates how to construct a categorical feature. Ordered boosting addresses a separate issue by computing a row's gradient using predictions based on earlier examples in a permutation. The notebook implements this one statistic from scratch. The fitted model handles categorical features internally. For time-dependent data, respect actual prediction times when splitting rows.

## Matrix form

Index rows in a chosen permutation. Let $C\in\{0,1\}^{n\times K}$ encode one of $K$ categories per row. The $n\times n$ matrix $M$ keeps only earlier rows from the same category. Use a fixed prior $p$ of weight $a>0$. The division is entrywise.

$$
M_{ij}=\mathbf1[j<i]\,(CC^\top)_{ij},\qquad t=(My+ap\mathbf1_n)\oslash(M\mathbf1_n+a\mathbf1_n)\tag{1}
$$

The product $CC^\top$ flags matching categories. Keeping only entries below its diagonal removes the current and later labels. This matrix illustrates one ordered statistic, separate from the gradient-fitting procedure.

### Derive the smoothed category statistic

A full-group target mean contains the current label with weight $1/n_c$.

For a singleton it gives the answer away.

In a random order restrict counts to earlier matching rows. Add $a>0$ pseudo-observations with mean $p$. Dividing the combined sum by the combined count yields the statistic in the table, a weighted average of the prefix mean and prior. At prediction time use training statistics only. Ordered boosting also uses prefix-based predictions to compute training gradients. These are distinct mechanisms.

The lab illustrates one smoothed binary statistic and fits CatBoost with native categorical data.

$$
t_i=\frac{\sum_{j<i}\mathbf1[c_j=c_i]y_j+a p}{\sum_{j<i}\mathbf1[c_j=c_i]+a}\tag{2}
$$

## Worked matrix example

$$
C=\begin{bmatrix}1&0\\0&1\\1&0\\1&0\end{bmatrix},\quad M=\begin{bmatrix}0&0&0&0\\0&0&0&0\\1&0&0&0\\1&0&1&0\end{bmatrix}\tag{3}
$$

$$
y=\begin{bmatrix}1\\0\\0\\1\end{bmatrix},\quad My=\begin{bmatrix}0\\0\\1\\1\end{bmatrix},\quad t=\begin{bmatrix}.5\\.5\\.75\\.5\end{bmatrix}\tag{4}
$$

For shops A, B, A, A with $a=1$ and $p=0.5$, the fourth row sees only rows one and three. Its value is $(1+0.5)/(2+1)$. Use running category counts to implement this statistic without allocating the dense matrix.

### What a future order would see

After all four outcomes are known, shop A has two returns in three orders. Its next order receives $(2+0.5)/(3+1)=0.625$. This value is valid for the next order because the fourth outcome is now available.

## A triangular matrix shows exactly which labels are visible

In one fixed training order, let $D=\operatorname{diag}(M\mathbf1_n+a\mathbf1_n)$. Treat the order, categories and prior as fixed independently of the current response. The vector of smoothed statistics is affine in the labels,

$$
t=D^{-1}My+apD^{-1}\mathbf1_n.\tag{5}
$$

Its derivative with respect to the training labels is $D^{-1}M$. The matrix $M$ is strictly lower triangular, so multiplying its rows by positive scalars leaves every diagonal and upper-triangular entry zero. Therefore $\partial t_i/\partial y_j=0$ for every $j\ge i$ in that order.

For orders A, B, A, A with $a=1$ the last row of the derivative is $(1/3,0,1/3,0)$. Flipping the third label changes the fourth feature by $1/3$. Flipping the fourth label changes none of these training features.

There is an important assumption in this proof. If the prior is the full-sample target average $\bar y$, its derivative adds $aD^{-1}\mathbf1_n\mathbf1_n^\top/n$, which has a nonzero diagonal. A fixed prior preserves the argument. At prediction time, a new example may use the available training labels. The triangular calculation illustrates the ordered feature statistic, while ordered boosting also controls which predictions form gradients.

### Trace one matrix entry

![Read the fourth shop statistic before smoothing. Earlier matches M (4 by 4) times Labels y (4 by 1) gives Prior returns (4 by 1). Row 4, column 1 gives 1.](../diagrams/matrix/36_catboost.svg)

Rows one and three contribute. Add the prior mass 0.5 and divide by the two matches plus one pseudo-observation.

## Further analysis

**How much can a prior protect a rare category?**

Suppose a category has m earlier labels and a fixed prior worth a pseudo-count a. Bound the change in the next ordered statistic if exactly one earlier binary label flips. What if the current label flips?

For earlier label sum $S$ and prior probability $p$, the statistic is $T=(S+ap)/(m+a)$ with $a>0$. A previous binary flip changes $S$ by one in magnitude, so

$$
|\Delta T|=1/(m+a).\tag{6}
$$

The current row's own label has effect zero because it is absent from $S$. A larger prior reduces sensitivity but pulls rare categories more strongly toward $p$. The calculation assumes the prior itself is fixed independently of the row being encoded.

**Implementation problem.** Change a single label in a sequence from the same category. Compare the entire sequence of ordered encodings before and after the change.

[Companion problem set](../notebooks/36_catboost.ipynb) · [Study note](../notes/36_catboost.md#problems)

**Connection to [Stacking (Stacked Generalization)](31_stacking.md).** Compare the structures of a prefix mask and a fold mask. Which target values are hidden by each?

## Quick revision

**What to remember.** A prefix statistic excludes the current training label. Deployment uses information from the training set.

**Recall.** Which entries in $M$ guarantee that changing the last label cannot change any training encoding?

<details>
<summary>Check your answer</summary>

The final column is zero because no training row comes later. A future observation from A can use that last label once it is known.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/36_catboost.ipynb)

## Notebook experiment

Flip only the second outcome, the sole observation for shop B. Compare full-group means and ordered statistics.

<details>
<summary>How to interpret the experiment</summary>

The full-group feature for B changes from zero to one. Its ordered feature stays at the prior because no B was observed earlier. A later B would legitimately benefit from the earlier outcome.

</details>

### From the example to a fitted model

A store identifier and a measurement influence the class. The evaluation targets future observations from the same store population. To study unseen stores, group the split by store.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{7}
$$

On each training fold preserve category strings and numeric values. Learn categorical statistics and ordered tree updates using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. The first column contains category strings. Inspect the gap as deeper trees learn finer interactions with a numeric feature.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathcal C\times\mathbb R\times\{0,1\}$, consider boosted trees with categorical features. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{8}
$$

</details>

## Cost and failure modes

One prefix pass is expected $O(n)$ time and $O(K)$ storage for $K$ categories with a hash table. Tree training adds work per round. Pool rare categories or strengthen smoothing if estimates vary greatly by permutation. Split by entity when deployment involves new entities.

## Check your understanding

1. Flip only the last label. Which training encodings change and which future encodings change?
2. Compare prefix statistics under two permutations after restoring the original row order. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

No training encoding changes. Each uses labels strictly earlier in the permutation. Future A changes from $2.5/4$ to $1.5/4$. Future B stays the same.

</details>

[Compare with AdaBoost](37_adaboost.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

Further reading · [Prokhorenkova et al., CatBoost](https://arxiv.org/abs/1706.09516)

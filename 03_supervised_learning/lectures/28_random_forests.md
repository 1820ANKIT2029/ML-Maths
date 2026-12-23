# 03.6a · Random Forests

**Module 03** · Supervised Learning · Syllabus 6a · [Open the notebook](../notebooks/28_random_forests.ipynb)  
**Prerequisite** · [Extra Trees (Extremely Randomized Trees)](27_extra_trees.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#the-part-of-the-variance-that-tree-count-cannot-remove) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

A random forest trains trees on bootstrap samples and considers a random subset of features at each node. It averages the resulting predictions. Shared variation between trees limits the benefit of adding more.

**Why can adding more trees stop helping even when their individual predictions vary?**

![For individual variance 4, independent tree averages approach zero variance. With correlation 0.25 they approach 1, and with correlation 0.8 they approach 3.2.](../diagrams/28_random_forests.svg)

*At correlation 0.25, increasing the forest from 3 to 30 trees reduces variance from 2 to 1.1. The remaining shared component is 1.*

## Build a forest one decision at a time

A deep tree may change its first split when only a few training rows change. A forest makes many versions of that tree and averages their predictions. The useful question is how to make their errors different enough for the average to help.

### What happens during fitting?

1. Draw $n$ row indices with replacement from the $n$ training cases. Some rows repeat and some are absent. This is a bootstrap sample.
2. Start a decision tree on those rows. At each node draw a fresh subset of candidate features. Search thresholds only among those features. A strong feature excluded at the root can appear again in a child.
3. Grow the tree under the chosen size limits. Save its leaf means for regression or class proportions for classification. Repeat with new random draws.

Ordinary tree bagging can consider every feature at each node. Restricting candidates makes it harder for one dominant column to force every tree into the same structure.

### Make one prediction

A new order reaches leaves containing 8 delays among 10 orders, 1 among 5 and 3 among 4. Averaging the leaf probabilities gives

$$
\hat p=\frac{0.8+0.2+0.75}{3}=\frac{7}{12}\approx0.583.\tag{1}
$$

With a threshold of 0.5 the prediction is late. Pooling the counts would give $12/19$, which weights large leaves more heavily. The forest here gives each tree one equal share.

### What can averaging remove?

Write the prediction of tree $b$ at a fixed input as $f_b$. Variance describes how that prediction fluctuates across repeated fits. Pairwise correlation measures how often two trees move together. The formula below concerns real-valued predictions, so the example with variance 4 is in regression units. Binary accuracy is a separate measurement.

## Matrix form

For $q$ queries and $B$ trees, stack positive-class probabilities or scalar predictions as columns of $F\in\mathbb R^{q\times B}$. At a fixed query let $\Sigma$ be the $B\times B$ covariance of the predictions across repeated fits. Assume equal variance $v$ and common pairwise correlation $\rho$.

$$
\bar f=F\mathbf1_B/B,\qquad \Sigma=v[(1-\rho)I_B+\rho\mathbf1_B\mathbf1_B^\top]\tag{2}
$$

$$
\operatorname{Var}(\bar f_i)=\frac{\mathbf1_B^\top\Sigma\mathbf1_B}{B^2}=v\left(\rho+\frac{1-\rho}{B}\right)\tag{3}
$$

The variance of an average is a sum of covariances. There are $B$ diagonal terms and $B(B-1)$ off-diagonal terms. Only the unshared contribution goes to zero as the forest grows.

### Derive the limit of averaging

Train trees on bootstrap samples and draw fresh candidate features at each split. Average their leaf probabilities for classification.

For a scalar prediction at a fixed query assume equal variance $v$ and pairwise correlation $\rho$. Expand the variance of the sum. Its $B$ diagonal terms give $Bv$ and its $B(B-1)$ ordered cross terms give $B(B-1)\rho v$. Divide by $B^2$ to obtain the result. Feature sampling aims to reduce the shared component. A tree can also predict rows absent from its bootstrap sample for out-of-bag checks.

## Worked matrix example

$$
F=\begin{bmatrix}0.8&0.2&0.75\\0.2&0.3&0.1\end{bmatrix},\quad \bar f=\tfrac13F\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}7/12\\1/5\end{bmatrix}\tag{4}
$$

At threshold 0.5 the first row is positive and the second negative. Each tree has equal weight regardless of leaf size. For the separate regression example in the figure, $v=4$ and $\rho=0.25$ give $1+3/B$.

### Separate variance reduction from classification accuracy

With $v=4$, $\rho=.25$ and $B=3$ the average variance is $4(.25+.75/3)=2$. With 30 trees it is 1.1. Even infinitely many would leave 1. With independent trees the three-tree variance would be $4/3$.

## The part of the variance that tree count cannot remove

Let $\mathcal D$ be the random training set and $\xi_b$ the random choices for tree $b$. For one fixed query assume independent, identically distributed draws of $\xi_b$ given $\mathcal D$. Write $m(\mathcal D)=E[f_b\mid\mathcal D]$ and $s^2(\mathcal D)=\operatorname{Var}(f_b\mid\mathcal D)$. Conditional independence gives

$$
E[\bar f\mid\mathcal D]=m(\mathcal D),\qquad
\operatorname{Var}(\bar f\mid\mathcal D)=s^2(\mathcal D)/B.\tag{5}
$$

Apply the law of total variance to separate the two sources of variability.

$$
\operatorname{Var}(\bar f)=
\operatorname{Var}_{\mathcal D}(m(\mathcal D))
+\frac1B E_{\mathcal D}[s^2(\mathcal D)].\tag{6}
$$

Two different trees have conditional covariance zero. Their unconditional covariance equals $\operatorname{Var}_{\mathcal D}(m(\mathcal D))$ because both use the same training set. In the equal-correlation formula, this is precisely the $\rho v$ term. Growing more trees makes the average less sensitive to the seed. It cannot supply new independent training observations.

For the probability matrix in the example, each row is one query. The columns are three predictions on that same query. A covariance over repeated training sets cannot be estimated from those two rows alone.

### Trace one matrix entry

![Average across trees for each query. Tree predictions (2 by 3) times Equal weights (3 by 1) gives Forest mean (2 by 1). Row 1, column 1 gives 7/12.](../diagrams/matrix/28_random_forests.svg)

The first row averages to 7/12. Each tree has the same weight even though the reached leaves have different sample sizes.

## Further analysis

**How often can a tree see an informative feature?**

At a node, 3 of 10 features carry useful information. Compute the chance that a random subset of four distinct candidates includes at least one useful feature.

Let $d$ denote all features, $s$ useful features and $m$ the number sampled uniformly without replacement. Counting all-uninformative subsets gives

$$
P(\text{useful candidate})=1-\frac{\binom{d-s}{m}}{\binom d m}.\tag{7}
$$

For four candidates this is $1-35/210=5/6$. Increasing the candidate count improves access to signal. It can also cause many trees to select the same strong split. This calculation concerns the candidate set before evaluating actual gains.

**Implementation problem.** Enumerate candidate subsets and compare the exact fraction with the combinatorial answer for several subset sizes.

[Companion problem set](../notebooks/28_random_forests.ipynb) · [Study note](../notes/28_random_forests.md#problems)

**Connection to [Bagging (Bootstrap Aggregating)](29_bagging.md).** Which source of tree diversity remains when every feature is available at a split?

## Quick revision

**What to remember.** The shared error between trees limits the variance reduction from averaging.

**Recall.** What happens when the trees move in perfect agreement?

<details>
<summary>Check your answer</summary>

At $\rho=1$ the variance stays at $v$. Adding copies cannot remove shared errors. Random feature selection can lower correlation but can also weaken individual trees.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/28_random_forests.ipynb)

## Notebook experiment

Double the forest size repeatedly. Compare trees with independent prediction errors to trees with strongly correlated errors.

<details>
<summary>How to interpret the experiment</summary>

For correlation 0.8 the variance cannot fall below 3.2 in this model. Once a forest has enough trees, changing feature sampling or improving features may help more than adding another hundred trees.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{8}
$$

Keep the selected columns in their original units. Estimate tree structures and leaf probabilities using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Look for diminishing returns as tree count increases. The variance formula concerns predictions, so the accuracy curve need not be monotone.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider averages of bootstrap trees with feature sampling. Use misclassification loss $\mathbf1[\hat y\ne y]$ for the final decision. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{9}
$$

</details>

## Cost and failure modes

For $m$ tested features, balanced trees with efficient split search take roughly $O(Bmn\log n)$ time and $O(Bn)$ nodes. Correlated predictors can share or mask importance. Compare permutation importance on held-out folds and check performance as tree count grows.

## Check your understanding

1. Solve for the minimum number of trees giving variance at most 1.25 in the example.
2. Fix tree count and compare one versus two candidate features at each split. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The variance is $1+3/B$. Solving $3/B\le.25$ gives $B\ge12$.

</details>

[Compare with Bagging (Bootstrap Aggregating)](29_bagging.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

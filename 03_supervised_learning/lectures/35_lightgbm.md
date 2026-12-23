# 03.6h · LightGBM

**Module 03** · Supervised Learning · Syllabus 6h · [Open the notebook](../notebooks/35_lightgbm.ipynb)  
**Prerequisite** · [XGBoost](34_xgboost.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-a-histogram-can-be-subtracted) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

LightGBM grows the available leaf with the best valid improvement. Histograms reduce the number of thresholds to score. The number of leaves and maximum depth control different aspects of the tree.

**How can a tree spend its next split where it reduces the most loss?**

![The root gives candidates L with gain 8 and R with gain 3. Splitting L produces LL with gain 5 and LR with gain 1. LL is selected before R.](../diagrams/35_lightgbm.svg)

*Once L has split, compare all three available gains. LL wins with 5, even though R is closer to the root.*

## Spend a limited number of leaves where they help most

After the first split, one region of the feature space may already be easy to predict while another contains a difficult pattern. LightGBM can grow the most promising current leaf next. This is called leaf-wise or best-first growth.

Suppose the left leaf can improve the objective by 8 and the right by 3. Split the left. Its children now offer gains of 5 and 1. The next choice is between 5, 1 and the untouched 3. The leaf with gain 5 wins, so one branch becomes deeper before the other branch grows at all.

### How the split search stays manageable

A histogram collects gradient and Hessian sums for each feature bin. Sweeping bin boundaries gives candidate splits without reconsidering every raw input value. If a parent histogram is known, the histogram of one child can be obtained by subtracting the sibling from the parent.

$$
G_{R,b}=G_{P,b}-G_{L,b},\qquad H_{R,b}=H_{P,b}-H_{L,b}.\tag{1}
$$

Here $b$ is a bin index. The identities hold because every parent row goes to exactly one child.

### Leaf count and depth measure different things

A binary tree with eight leaves can be balanced with depth three or form a chain with depth seven. A leaf budget alone permits highly localized rules. Set a minimum number of observations per leaf and examine validation error. The additional sampling and bundling techniques below concern computational work. The notebook isolates the effect of a leaf budget without enabling gradient-based sampling.

## Matrix form

For one feature at a node let $B\in\{0,1\}^{n\times b}$ assign each row to one of $b$ bins. The $b\times2$ histogram $T$ sums gradients and Hessians. A $(b-1)\times b$ prefix matrix $L$ with $L_{ij}=\mathbf1[j\le i]$ gives left-child totals for every internal cut.

$$
T=B^\top[g,\ h],\qquad T_L=LT,\qquad T_R=\mathbf1_{b-1}(\mathbf1_b^\top T)-T_L\tag{2}
$$

$$
(\ell^*,s^*)=\arg\max_{\ell,s}\Delta_{\ell s}\tag{3}
$$

There are two comparisons. A prefix scan finds the best cut inside each leaf. The best-first rule then compares those winning gains across all current leaves.

### Select the next leaf and account for sampling

Bin continuous features and accumulate gradients and Hessians.

For each leaf scan prefix sums and compute the regularized gain from the previous lesson. A split changes only its own leaf cost, so picking the largest available positive reduction gives the best immediate improvement. This leaf-wise rule can grow asymmetric trees.

Optional gradient-based one-side sampling retains large gradients and samples smaller ones with probability $q$. Weight each sampled small term by $1/q$ since $E[I_i g_i/q]=g_i$. This preserves expected totals, though nonlinear gains can still be biased. Exclusive feature bundling packs rarely co-active columns into distinct bin ranges.

$$
\ell^*=\arg\max_{\ell\in L}\max_{s\in S_\ell}\Delta(\ell,s)\tag{4}
$$

## Worked matrix example

$$
T=\begin{bmatrix}3&2\\-1&1\\-2&1\end{bmatrix},\qquad \begin{bmatrix}1&0&0\\1&1&0\end{bmatrix}T=\begin{bmatrix}3&2\\2&3\end{bmatrix}\tag{5}
$$

$$
\Delta=\begin{bmatrix}1&3\\5&2\end{bmatrix}\quad\Longrightarrow\quad (\ell^*,s^*)=(2,1)\tag{6}
$$

For the histogram, total $(G,H)=(0,4)$ minus left totals gives right totals $(-3,2)$ and $(-2,1)$. The separate illustrative gain matrix has leaves as rows and candidates as columns. Its largest entry selects the second leaf and its first split.

### A separate calculation for gradient sampling

Suppose available gains for leaf A are $(1,3)$ and for B $(5,2)$. Pick B's first split for a reduction of 5. If gradients $(8,1,3)$ retain 8 and uniformly sample one of the other two, the weighted total is either $8+2(1)=10$ or $8+2(3)=14$. Their expectation is 12.

## Why a histogram can be subtracted

Represent a parent node by a binary row mask $p\in\{0,1\}^n$. Let $U=[g,h]$ contain the gradient and Hessian columns. With a common bin assignment $B$, the histogram for any subset is a linear function of its mask,

$$
T(p)=B^\top\operatorname{diag}(p)U.\tag{7}
$$

If $\ell$ and $r$ are the disjoint child masks, $p=\ell+r$. Distribute the diagonal and the two matrix products.

$$
T(p)=T(\ell)+T(r)
\quad\Longrightarrow\quad T(r)=T(p)-T(\ell).\tag{8}
$$

For the example parent histogram with three bins, put bin 0 alone on the left. Its histogram has rows $(3,2),(0,0),(0,0)$. Subtracting from the parent gives right rows $(0,0),(-1,1),(-2,1)$. Summing on the right gives $(-3,2)$, agreeing with the first prefix cut.

This is useful when one child is much smaller. Accumulate that child's statistics directly, then recover the larger child's histogram by subtraction. The identity requires identical bin definitions and derivatives for the same boosting round. Recomputing the bin edges separately in each child would break it.

**Two searches.** A tree stores the best feasible gain for each current leaf. A priority queue can then select the next leaf by its winning gain. The bin calculation answers which threshold to try within a leaf. The queue answers which leaf to expand.

### Trace one matrix entry

![Compute left statistics for every possible cut. Prefix matrix L (2 by 3) times Histogram T (3 by 2) gives Left totals (2 by 2). Row 2, column 1 gives 2.](../diagrams/matrix/35_lightgbm.svg)

After bin 1 the left gradient is 3 − 1 = 2. The adjacent Hessian total is 2 + 1 = 3.

## Further analysis

**Does an unbiased gradient estimate give an unbiased split score?**

A retained gradient contributes 5. Two smaller gradients are 1 and minus 1. Sample exactly one of the small gradients and double it. Compare the expected gradient sum and its squared score with the exact values.

Let the exact gradient sum be $G=5$. The reweighted sum $\hat G$ is 7 or 3 with equal probability. For fixed positive denominator $D$ in a quadratic leaf score,

$$
E[\hat G^2/D]=\frac{G^2+\operatorname{Var}(\hat G)}{D}=\frac{29}{D}.\tag{9}
$$

The exact score is $25/D$. Reweighting recovers a linear sum in expectation, yet squaring introduces a variance term. This illustration holds the Hessian denominator fixed. With random denominators and parent subtraction, the direction of bias in an entire split gain needs a separate analysis.

**Implementation problem.** Enumerate the two equally likely estimates. Verify the gap between the average squared score and the full score using the variance identity.

[Companion problem set](../notebooks/35_lightgbm.ipynb) · [Study note](../notes/35_lightgbm.md#problems)

**Connection to [XGBoost](34_xgboost.md).** Identify the numerator and denominator that become random when rows are sampled before a split is scored.

## Quick revision

**What to remember.** Leaf-wise growth assigns the next split to the most promising leaf. The leaf budget controls complexity.

**Recall.** When does a deeper node get expanded before a shallower node?

<details>
<summary>Check your answer</summary>

When its best valid gain exceeds the best gain of every other available leaf. A fixed leaf budget therefore need not yield a balanced tree.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/35_lightgbm.ipynb)

## Notebook experiment

Simulate three best-first choices. Which branch gets split before its sibling?

<details>
<summary>How to interpret the experiment</summary>

The left child of L wins before R. Once LL is split, its new gains are small enough that R becomes the next priority. The scores in this exercise are supplied, so the example isolates scheduling from gradient calculations.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

Keep the selected columns in their original units. Estimate bin edges and successive leaf updates using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Vary the leaf budget. The sampling example above is separate from this standard gradient boosting fit.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider leaf-wise additive trees. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

A histogram scan costs $O(db)$ per leaf for $b$ bins after accumulation. Caching $L$ such histograms uses $O(Ldb)$ storage. Limit leaves and impose minimum child sizes to control deep branches. Check small subgroups for overfitting.

## Check your understanding

1. Compute the variance of the sampled total and explain why rare large gradients are retained.
2. Raise the minimum child size and see whether the largest leaf budget still helps. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Both outcomes are two units from their mean, so the variance is $(4+4)/2=4$. Keeping the large term fixed removes its sampling variability from the total.

</details>

[Compare with Histogram-based Gradient Boosting](38_histogram_boosting.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

Further reading · [Ke et al., LightGBM](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)

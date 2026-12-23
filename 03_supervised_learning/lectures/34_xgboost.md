# 03.6g · XGBoost

**Module 03** · Supervised Learning · Syllabus 6g · [Open the notebook](../notebooks/34_xgboost.ipynb)  
**Prerequisite** · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-the-leaf-optimization-separates-into-scalar-solves) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

XGBoost scores a proposed tree using both slopes and curvatures of the loss. It penalizes large leaf values and requires a split to justify the cost of another leaf.

**When is an extra split worth the cost of two leaf weights?**

![Four gradients 2, 2, −2, −2 sum to zero. After splitting, each leaf has Hessian sum 2, gradient sum plus or minus 4 and an optimal update of minus or plus 1.](../diagrams/34_xgboost.svg)

*With weight penalty 2, each child improves the quadratic objective by 2. Subtract the split cost of 1 to obtain gain 3.*

## Use the slope and curvature to choose a correction

Suppose a new tree sends several orders into one leaf. Every order in that leaf receives the same adjustment $w$ to its current prediction $F_i$. XGBoost estimates how useful that adjustment will be before committing to the split.

For each row compute the first derivative $g_i$ and second derivative $h_i$ of loss with respect to $F_i$. The first indicates which direction reduces loss. The second describes how quickly the slope changes as we move.

| Loss | $g_i$ | $h_i$ |
|---|---|---|
| Half squared error | $F_i-y_i$ | $1$ |
| Binary log loss on log odds $F_i$ | $p_i-y_i$ | $p_i(1-p_i)$ |

### A leaf solves a small optimization problem

Over the rows in a leaf let $G=\sum_i g_i$ and $H=\sum_i h_i$. The change in loss predicted by a quadratic approximation is $Gw+Hw^2/2$. Add a weight penalty $\lambda w^2/2$. The derivative becomes $G+(H+\lambda)w$, so the best update is $-G/(H+\lambda)$.

For half squared error and zero penalty this equals the mean residual. With $\lambda>0$ the mean is multiplied by $n_{\rm leaf}/(n_{\rm leaf}+\lambda)$. Small leaves shrink more strongly. For logistic loss, small curvature can also give a small denominator. The minimum child weight parameter checks the child Hessian sum, which equals a row count only in special cases.

### Two distinct penalties

The weight penalty $\lambda$ makes large leaf corrections expensive. The split penalty $\gamma$ requires enough improvement to justify another leaf. The derivation below omits L1 regularization and uses the full proposed update before learning-rate shrinkage.

## Matrix form

For $n$ rows define gradients $g_i$ and Hessians $h_i$ with respect to the current prediction. Let $H=\operatorname{diag}(h)$ and $Z\in\{0,1\}^{n\times L}$ denote a proposed partition. We use an L2 penalty $\lambda$ and leaf cost $\gamma$.

$$
\tilde J(w)=g^\top Zw+\tfrac12w^\top(Z^\top HZ+\lambda I_L)w+\gamma L\tag{1}
$$

$$
(Z^\top HZ+\lambda I_L)w=-Z^\top g\tag{2}
$$

A second-order approximation prices a leaf update using both gradient and curvature. With $G_j=\sum_{i\in j}g_i$ and $H_j=\sum_{i\in j}h_i$, the solve reduces to $w_j=-G_j/(H_j+\lambda)$.

### Derive the optimal leaf and split gain

Expand each loss around the current score by $g_iw+h_iw^2/2$ for a proposed leaf update. Sum first and second derivatives inside each leaf as $G,H$.

With L2 weight penalty and per-leaf cost the objective contribution is $Gw+(H+\lambda)w^2/2+\gamma$.

For $H+\lambda>0$ the derivative vanishes at the displayed weight.

Substitution gives $\gamma-G^2/[2(H+\lambda)]$. Subtract two child costs from the parent cost to obtain gain.

Apply shrinkage after choosing the tree.

$$
w^*=-G/(H+\lambda),\qquad \mathrm{gain}=\tfrac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\right]-\gamma\tag{3}
$$

## Worked matrix example

$$
Z=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix},\quad g=\begin{bmatrix}2\\2\\-2\\-2\end{bmatrix},\quad H=I_4,\quad\lambda=2\tag{4}
$$

$$
\begin{bmatrix}4&0\\0&4\end{bmatrix}w=-\begin{bmatrix}4\\-4\end{bmatrix}\quad\Longrightarrow\quad w=\begin{bmatrix}-1\\1\end{bmatrix}\tag{5}
$$

Each diagonal entry is a leaf Hessian sum plus 2. The unsplit gradient sum is zero. At $\gamma=1$ the net gain is $\tfrac12(16/4+16/4)-1=3$ before learning-rate shrinkage.

### Compare two split decisions

Hold the gradients, Hessians and L2 penalty fixed. Raising $\gamma$ from 1 to 5 changes gain from $4-1=3$ to $4-5=-1$. The proposed child weights are unchanged, yet the split is rejected. This separates the effect of a structural penalty from the shrinkage of the leaf weights.

## Why the leaf optimization separates into scalar solves

Let $z_j$ be column $j$ of the routing matrix. An observation belongs to exactly one leaf. For $j\ne k$, $z_{ij}z_{ik}=0$ at every row. Since the example Hessian is diagonal,

$$
(Z^\top H Z)_{jk}=\sum_i h_i z_{ij}z_{ik}
=\begin{cases}
H_j=\sum_{i\in j}h_i & j=k,\\
0 & j\ne k.
\end{cases}\tag{6}
$$

Similarly $G=Z^\top g$ stacks the gradient totals. The entire quadratic surrogate is therefore $\sum_j [G_jw_j+(H_j+\lambda)w_j^2/2+\gamma]$. Completing the square in each coordinate gives

$$
\frac{H_j+\lambda}{2}\left(w_j+\frac{G_j}{H_j+\lambda}\right)^2
-\frac{G_j^2}{2(H_j+\lambda)}+\gamma.\tag{7}
$$

Assuming $H_j+\lambda>0$, the square vanishes at the optimum. The minimized contribution is the last two terms. Replacing one parent with two children pays exactly one additional leaf cost. That is why the split gain subtracts $\gamma$ once.

With the example data the two unregularized leaf Hessian sums are 2 each. Adding $\lambda=2$ gives a system matrix $4I_2$. The total gradient of the parent is zero, but its children have opposite gradients. A single constant correction would hide this structure.

### Trace one matrix entry

![Opposite gradients cancel in the parent. Routing Zᵀ (2 by 4) times Row gradients (4 by 1) gives Leaf gradients (2 by 1). Row 2, column 1 gives −4.](../diagrams/matrix/34_xgboost.svg)

The right gradient sum is −4. Changing sign and dividing by the regularized curvature 4 produces a correction of +1.

## Further analysis

**What does an absolute penalty do to the next leaf?**

Add an absolute penalty to a quadratic leaf objective. Find the exact minimum and the condition under which the optimal leaf contributes zero.

Let $G$ and $H$ sum the first and second derivatives in a leaf. Write $\lambda$ for the quadratic penalty and $\alpha$ for the absolute penalty. Assume $H+\lambda>0$. The local cost is $Gw+(H+\lambda)w^2/2+\alpha|w|$.

$$
w^*=-\frac{\operatorname{sign}(G)\max(|G|-\alpha,0)}{H+\lambda}.\tag{8}
$$

At zero the allowable derivatives form $[G-\alpha,G+\alpha]$. If this interval contains zero the best update vanishes. Otherwise differentiate on the side opposite the sign of $G$. The quadratic penalty shrinks active values while the absolute penalty introduces the cutoff.

**Implementation problem.** Compare the closed-form answer with a grid search for positive, small and negative gradient sums.

[Companion problem set](../notebooks/34_xgboost.ipynb) · [Study note](../notes/34_xgboost.md#problems)

**Connection to [Lasso Regression (L1)](03_lasso_regression.md).** Why does thresholding the gradient sum resemble thresholding a partial residual correlation?

## Quick revision

**What to remember.** Both gradient and curvature enter leaf weights. A split must pay for its additional complexity.

**Recall.** Why can we solve the system one leaf at a time?

<details>
<summary>Check your answer</summary>

Different leaf indicator columns never overlap on a row. Since $H$ is diagonal, all off-diagonal entries of $Z^\top HZ$ vanish. Positive diagonal curvature after regularization makes each minimizer unique.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/34_xgboost.ipynb)

## Notebook experiment

With exactly the same candidate split, can stronger weight regularization alone make it unprofitable?

<details>
<summary>How to interpret the experiment</summary>

Here the gain simplifies to $16/(2+\lambda)-1$. It reaches zero at 14. The row assignments did not change. The new leaf values became too small to justify their fixed cost.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

Keep the selected columns in their original units. Estimate split gains, partitions and leaf updates using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. A higher minimum gain rejects marginal splits. Watch for underfitting in the low-amplitude parts of the curve.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider regularized additive tree predictors. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

For $b$ bins and $d$ features, histogram construction at a node with $n$ rows costs $O(nd)$ time, followed by $O(db)$ scan time and working memory. Tiny Hessian totals amplify updates. Increase minimum child weight or regularization and monitor validation loss.

## Check your understanding

1. Find the smallest split cost that makes the example gain nonpositive.
2. Vary minimum child weight while holding the split penalty fixed. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The improvement before split cost is 4, so a cost of 4 gives a tie. Any higher cost rejects the split.

</details>

[Compare with LightGBM](35_lightgbm.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

Further reading · [Chen and Guestrin, XGBoost](https://arxiv.org/abs/1603.02754)

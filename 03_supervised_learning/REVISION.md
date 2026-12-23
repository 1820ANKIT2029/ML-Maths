# Supervised learning · Revision guide

[Module home](README.md) · [Matrix notation](#matrix-notation) · [All 43 topics](#topic-index) · [Practice questions](#practice-questions)

Open a topic name for its seven-section study note. **Lecture** opens the full derivation and **Recall** jumps to quick revision. For a calculation drill, open **Trace one matrix entry**, cover the rightmost matrix and compute the highlighted entry. Read the shapes under the factors first to decide how many terms belong in the sum.

## Matrix notation

Rows are examples. Vectors are columns unless transposed. A subscript such as $X_{i:}$ selects row $i$, while $X_{:j}$ selects column $j$. Letters are local to a lesson. For example, $K$ may denote the number of classes or a kernel matrix.

| Object | Shape | Meaning |
|---|---|---|
| $X$ | $n\times d$ | Training examples with $d$ columns |
| $X_*$ or $Q$ | $q\times d$ | New inputs with the same feature order |
| $y$, $w$ | $n\times1$, $d\times1$ | Observed responses and feature weights |
| $\mathbf1_n$, $I_d$ | $n\times1$, $d\times d$ | Ones vector and identity matrix |
| $Y$, $P$ | $n\times K$ | One-hot labels and predicted probabilities |
| $Z$ in tree lessons | $n\times L$ | One active leaf per row |
| $X^\top X$, $XX^\top$ | $d\times d$, $n\times n$ | Inner products between columns or between rows |

### How to read an equation

Consider a predicted value $\hat y_i=b+x_i^\top w$. Here $i$ picks one observation, the hat marks a prediction, $b$ sets the baseline, and $x_i^\top w$ adds the feature contributions. If $x_i=(2,3)^\top$, $w=(4,-1)^\top$ and $b=5$, the result is $5+2(4)+3(-1)=10$. Stacking the same calculation for $n$ observations gives $\hat y=b\mathbf1_n+Xw$.

| Symbol | How to read it |
|---|---|
| $A^\top$, $A^{-1}$ | Swap rows and columns, or undo an invertible square matrix. These operations are different. |
| $X_{i:}$, $X_{:j}$, $X_{ij}$ | All of row $i$, all of column $j$, or their single intersection. |
| $\sum_i u_i$, $\prod_i u_i$ | Add or multiply all indexed terms. |
| $\bar y$, $\hat y$, $y_*$ | Sample mean, fitted or predicted value, and a response at a new input. |
| $\mathbf1[E]$ | Indicator, equal to 1 when condition $E$ holds and 0 otherwise. |
| $\lVert w\rVert_1$, $\lVert w\rVert_2^2$ | Sum of absolute coefficients and sum of squared coefficients. An unmarked vector norm here is Euclidean. |
| $\arg\min_w J(w)$, $\arg\max_c s_c$ | Return the weights giving the smallest cost or the class giving the largest score. |
| $\partial J/\partial w_j$, $\nabla_w J$, $H$ | Derivative in one coordinate, vector of all first derivatives, and matrix of second derivatives when $H$ denotes the Hessian. |
| $P(A\mid B)$, $E[Y\mid x]$ | Probability of $A$ given $B$, and the average response expected at $x$. |
| $\mathcal N(\mu,\Sigma)$ | Gaussian distribution with mean $\mu$ and covariance $\Sigma$. For a single variable the second argument is its variance. |
| $\log$, $\exp$, $\propto$ | Natural logarithm unless a base is shown, its inverse, and equality up to a common multiplicative constant. |
| $a\leftarrow b$ | Update the value of $a$ using the expression on the right. |

An intercept can be a separate scalar $b$ in $Xw+b\mathbf1_n$ or a weight on a column of ones. Where $X$ already contains that column, $d$ includes it. Centering a feature subtracts its training mean. Standardization also divides by its training standard deviation.

| Operation | Meaning | NumPy equivalent |
|---|---|---|
| $Xw$ | One inner product per row | `X @ w` |
| $X^\top r$ | Accumulate residuals weighted by each feature | `X.T @ r` |
| $A\odot B$, $A\oslash B$ | Multiply or divide matching entries | `A * B`, `A / B` |
| $\operatorname{diag}(v)X$ | Scale row $i$ by $v_i$ | `v[:, None] * X` for a 1-D array |
| $\mathbf1[u>0]$ | Elementwise indicator, one when true | `(u > 0).astype(float)` |
| $[u]_+$ | Replace negative entries by zero | `np.maximum(u, 0)` |
| $Au=b$ | Solve a nonsingular square system | `np.linalg.solve(A, b)` |

**Shape check.** Adjacent dimensions must agree. The result retains the two outside dimensions. For $X$ of size $100\times5$ and $r$ of size $100\times1$, $X^\top r$ has size $5\times1$. This is the right shape for a gradient with respect to five weights. In NumPy, a 1-D vector has no row or column orientation. Mixing shapes `(n,)` and `(n, 1)` in a subtraction can accidentally produce an $n\times n$ matrix.

## Three calculations worth remembering

### 1. Turn a sum into a gradient

With $r=y-Xw$, the summed half squared error is $J=\frac12 r^\top r$. A small change $dw$ changes every residual by $dr=-X\,dw$. The two terms of the product rule are equal because both are scalars.

$$
dJ=\tfrac12[(dr)^\top r+r^\top dr]=r^\top dr=-r^\top X\,dw.
$$

Compare with $dJ=(\nabla_w J)^\top dw$ to obtain $\nabla_w J=-X^\top r$. Set that to zero for [least squares](notes/01_linear_regression.md). Adding $\lambda w^\top w/2$ gives the [ridge](notes/02_ridge_regression.md) gradient $-X^\top r+\lambda w$.

For [logistic regression](notes/05_logistic_regression.md) use $z=Xw$ and the per-row loss $\ell_i=\log(1+e^{z_i})-y_i z_i$. Its derivative is $p_i-y_i$, so the same multiplication by $X^\top$ gives the summed gradient $X^\top(p-y)$. For a mean loss divide by $n$. Changing a sum to a mean changes the relative strength of an unchanged penalty.

### 2. Read a transpose as a grouping operation

Take a fixed partition of four orders into two leaves. Let $Z$ route each order into its leaf.

$$
Z=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix},\qquad
y=\begin{bmatrix}1\\3\\7\\9\end{bmatrix},\qquad
Z^\top y=\begin{bmatrix}4\\16\end{bmatrix},\quad
Z^\top Z=\begin{bmatrix}2&0\\0&2\end{bmatrix}.
$$

In a [regression tree](notes/25_regression_trees.md), divide the sums by the counts to get leaf predictions 2 and 8. In [gradient boosting](notes/33_gradient_boosting.md), start at 5 and group $y-5\mathbf1$ instead. That gives corrections −3 and +3. In [XGBoost](notes/34_xgboost.md), the denominator becomes a sum of curvatures plus a penalty.

### 3. Move from features to similarities

Let $\Phi$ contain $n$ feature rows of width $m$. Solving in feature space uses an $m\times m$ matrix. In sample space use the $n\times n$ matrix $K=\Phi\Phi^\top$.

$$
(\Phi^\top\Phi+\lambda I_m)\Phi^\top
=\Phi^\top(\Phi\Phi^\top+\lambda I_n).
$$

When $\lambda>0$, solving $(K+\lambda I_n)\alpha=y$ gives the ridge weights $w=\Phi^\top\alpha$. A new feature vector $\phi_*$ therefore predicts $\phi_*^\top w=(\Phi\phi_*)^\top\alpha$. This explains the similarity weights in [kernel ridge](notes/22_kernel_ridge.md). The same identity gives a smaller readout system for [ELM](notes/43_elm.md) when there are more hidden units than examples.

## One design matrix, three learning problems

Use two observations at $x=-1$ and $x=1$, with labels 0 and 1. Include an intercept so that

$$
A=\begin{bmatrix}1&-1\\1&1\end{bmatrix},\qquad
y=\begin{bmatrix}0\\1\end{bmatrix},\qquad
A^\top A=2I_2,\quad A^\top y=\begin{bmatrix}1\\1\end{bmatrix}.
$$

Write $\theta=(b,w)^\top$ for the intercept and slope. Before reading each result, ask what the model considers a good prediction.

### Fit the labels as numbers

[Least squares](lectures/01_linear_regression.md) solves $2I_2\hat\theta=A^\top y$, so $b=w=1/2$. It interpolates both observations. At $x=3$ the fitted value is 2. A line fitted to zeros and ones can leave the probability interval.

### Fit the probability of class one

For [logistic regression](lectures/05_logistic_regression.md#further-analysis), let $p_i=\sigma(a_i^\top\theta)$, where $a_i^\top$ is design row $i$ and $\sigma(t)=1/(1+e^{-t})$. At $\theta=0$ both probabilities equal $1/2$. The summed negative log likelihood has gradient $g$ and Hessian $H$ given by

$$
g=A^\top(p-y)=\begin{bmatrix}0\\-1\end{bmatrix},\qquad
H=A^\top\operatorname{diag}(p_i(1-p_i))A=\tfrac12 I_2.
$$

The first [Newton update](lectures/10_irls.md) solves $H\Delta=-g$, giving a slope of 2 and intercept zero. Both labels are classified correctly. Increasing the slope further still improves likelihood. Perfect separation prevents a finite unpenalized optimum here.

### Fit a separating margin

For a [linear SVM](lectures/19_svm.md#further-analysis), recode the labels as $t=2y-\mathbf1$. Both signed scores $t_i a_i^\top\theta$ equal $w$ at $b=0$. The smallest norm slope achieving unit margin is 1. Increasing it further raises the penalty without reducing hinge loss.

**Check yourself.** Which of these three slopes would change if both inputs doubled and we wanted identical predictions at the rescaled locations?

<details>
<summary>Answer</summary>

All three slopes halve to preserve their original scores. The intercept stays fixed. With a fixed penalty on the slope, the cost of producing those scores falls by a factor of four. Refitting a penalized model after a unit change can therefore change its predictions.

</details>

## Topic index

Choose **Recall** for the review question or **Product** for the highlighted matrix calculation. The middle column names the computation to practice. The last column points to the modeling decision that often matters most.

### Linear models

| Lesson | Matrix calculation | Practical check |
|---|---|---|
| [01 · Linear regression](notes/01_linear_regression.md) · [Lecture](lectures/01_linear_regression.md) · [Recall](lectures/01_linear_regression.md#quick-revision) · [Product](lectures/01_linear_regression.md#trace-one-matrix-entry) | Solve $A^\top A\theta=A^\top y$ | Can the data identify every slope? |
| [02 · Ridge](notes/02_ridge_regression.md) · [Lecture](lectures/02_ridge_regression.md) · [Recall](lectures/02_ridge_regression.md#quick-revision) · [Product](lectures/02_ridge_regression.md#trace-one-matrix-entry) | Add $\lambda I$ to the Gram matrix | Standardize before shrinking slopes. |
| [03 · Lasso](notes/03_lasso_regression.md) · [Lecture](lectures/03_lasso_regression.md) · [Recall](lectures/03_lasso_regression.md#quick-revision) · [Product](lectures/03_lasso_regression.md#trace-one-matrix-entry) | Threshold the residual alignment | Check whether correlated features swap places. |
| [04 · Elastic net](notes/04_elastic_net.md) · [Lecture](lectures/04_elastic_net.md) · [Recall](lectures/04_elastic_net.md#quick-revision) · [Product](lectures/04_elastic_net.md#trace-one-matrix-entry) | Threshold, then divide by penalized curvature | Separate total strength from mixing fraction. |
| [05 · Logistic regression](notes/05_logistic_regression.md) · [Lecture](lectures/05_logistic_regression.md) · [Recall](lectures/05_logistic_regression.md#quick-revision) · [Product](lectures/05_logistic_regression.md#trace-one-matrix-entry) | Accumulate $X^\top(p-y)$ | Choose a threshold using error costs. |
| [06 · Softmax regression](notes/06_softmax_regression.md) · [Lecture](lectures/06_softmax_regression.md) · [Recall](lectures/06_softmax_regression.md#quick-revision) · [Product](lectures/06_softmax_regression.md#trace-one-matrix-entry) | Normalize every row of $XW^\top$ | Use when classes are mutually exclusive. |
| [07 · Polynomial regression](notes/07_polynomial_regression.md) · [Lecture](lectures/07_polynomial_regression.md) · [Recall](lectures/07_polynomial_regression.md#quick-revision) · [Product](lectures/07_polynomial_regression.md#trace-one-matrix-entry) | Construct powers and interactions in $\Phi$ | Check rank and predictions near the edges. |
| [08 · Bayesian linear regression](notes/08_bayesian_linear_regression.md) · [Lecture](lectures/08_bayesian_linear_regression.md) · [Recall](lectures/08_bayesian_linear_regression.md#quick-revision) · [Product](lectures/08_bayesian_linear_regression.md#trace-one-matrix-entry) | Update the weight precision and mean | Include noise for future observations. |
| [09 · Generalized linear models](notes/09_generalized_linear_models.md) · [Lecture](lectures/09_generalized_linear_models.md) · [Recall](lectures/09_generalized_linear_models.md#quick-revision) · [Product](lectures/09_generalized_linear_models.md#trace-one-matrix-entry) | Apply the inverse link to $Xw$ | Match the response distribution and exposure. |
| [10 · IRLS](notes/10_irls.md) · [Lecture](lectures/10_irls.md) · [Recall](lectures/10_irls.md#quick-revision) · [Product](lectures/10_irls.md#trace-one-matrix-entry) | Solve a weighted normal equation | Check curvature when scores are extreme. |

### Instance-based methods

| Lesson | Matrix calculation | Practical check |
|---|---|---|
| [11 · K-nearest neighbors](notes/11_knn.md) · [Lecture](lectures/11_knn.md) · [Recall](lectures/11_knn.md#quick-revision) · [Product](lectures/11_knn.md#trace-one-matrix-entry) | Average the nearest labels with $AY$ | Choose how many rows contribute. |
| [12 · Radius neighbors](notes/12_radius_neighbors.md) · [Lecture](lectures/12_radius_neighbors.md) · [Recall](lectures/12_radius_neighbors.md#quick-revision) · [Product](lectures/12_radius_neighbors.md#trace-one-matrix-entry) | Count and normalize with $MY$ | Measure coverage before applying a fallback. |

### Probabilistic models

| Lesson | Matrix calculation | Practical check |
|---|---|---|
| [13 · Naive Bayes](notes/13_naive_bayes.md) · [Lecture](lectures/13_naive_bayes.md) · [Recall](lectures/13_naive_bayes.md#quick-revision) · [Product](lectures/13_naive_bayes.md#trace-one-matrix-entry) | Add class priors to feature log scores | Decide whether repetition or absence matters. |
| [14 · Bayesian networks](notes/14_bayesian_networks.md) · [Lecture](lectures/14_bayesian_networks.md) · [Recall](lectures/14_bayesian_networks.md#quick-revision) · [Product](lectures/14_bayesian_networks.md#trace-one-matrix-entry) | Multiply factors and sum out missing states | Distinguish missing evidence from a known zero. |
| [15 · Gaussian processes](notes/15_gaussian_processes.md) · [Lecture](lectures/15_gaussian_processes.md) · [Recall](lectures/15_gaussian_processes.md#quick-revision) · [Product](lectures/15_gaussian_processes.md#trace-one-matrix-entry) | Condition a joint Gaussian covariance | Separate length scale from noise variance. |
| [16 · LDA](notes/16_lda.md) · [Lecture](lectures/16_lda.md) · [Recall](lectures/16_lda.md#quick-revision) · [Product](lectures/16_lda.md#trace-one-matrix-entry) | Solve one pooled covariance system | Check the common covariance assumption. |
| [17 · QDA](notes/17_qda.md) · [Lecture](lectures/17_qda.md) · [Recall](lectures/17_qda.md#quick-revision) · [Product](lectures/17_qda.md#trace-one-matrix-entry) | Compute a distance and determinant per class | Check observations per covariance estimate. |
| [18 · Mixture discriminant analysis](notes/18_mixture_discriminant_analysis.md) · [Lecture](lectures/18_mixture_discriminant_analysis.md) · [Recall](lectures/18_mixture_discriminant_analysis.md#quick-revision) · [Product](lectures/18_mixture_discriminant_analysis.md#trace-one-matrix-entry) | Normalize components, then classes | Check for multiple modes and component collapse. |

### Kernel and margin methods

| Lesson | Matrix calculation | Practical check |
|---|---|---|
| [19 · Linear SVM](notes/19_svm.md) · [Lecture](lectures/19_svm.md) · [Recall](lectures/19_svm.md#quick-revision) · [Product](lectures/19_svm.md#trace-one-matrix-entry) | Compute signed scores $D(Xw+b\mathbf1)$ | A correct label can still incur hinge loss. |
| [20 · SVR](notes/20_svr.md) · [Lecture](lectures/20_svr.md) · [Recall](lectures/20_svr.md#quick-revision) · [Product](lectures/20_svr.md#trace-one-matrix-entry) | Clip residuals inside a tolerance band | Choose tolerance in response units. |
| [21 · Kernel SVM](notes/21_kernel_svm.md) · [Lecture](lectures/21_kernel_svm.md) · [Recall](lectures/21_kernel_svm.md#quick-revision) · [Product](lectures/21_kernel_svm.md#trace-one-matrix-entry) | Build the signed Gram matrix $DKD$ | Check kernel validity and feature scale. |
| [22 · Kernel ridge](notes/22_kernel_ridge.md) · [Lecture](lectures/22_kernel_ridge.md) · [Recall](lectures/22_kernel_ridge.md#quick-revision) · [Product](lectures/22_kernel_ridge.md#trace-one-matrix-entry) | Solve $(K+\lambda I)\alpha=y$ | Choose the kernel and penalty together. |
| [23 · Relevance vector machines](notes/23_rvm.md) · [Lecture](lectures/23_rvm.md) · [Recall](lectures/23_rvm.md#quick-revision) · [Product](lectures/23_rvm.md#trace-one-matrix-entry) | Update one precision per basis | Watch how many centers survive. |

### Decision trees

| Lesson | Matrix calculation | Practical check |
|---|---|---|
| [24 · Classification trees](notes/24_decision_trees.md) · [Lecture](lectures/24_decision_trees.md) · [Recall](lectures/24_decision_trees.md#quick-revision) · [Product](lectures/24_decision_trees.md#trace-one-matrix-entry) | Count classes with $Z^\top Y$ | Compare impurity reduction and fragmentation. |
| [25 · Regression trees](notes/25_regression_trees.md) · [Lecture](lectures/25_regression_trees.md) · [Recall](lectures/25_regression_trees.md#quick-revision) · [Product](lectures/25_regression_trees.md#trace-one-matrix-entry) | Solve for leaf means using $Z^\top Z$ | Constant leaves cannot continue a trend. |
| [26 · Pruning](notes/26_pruning.md) · [Lecture](lectures/26_pruning.md) · [Recall](lectures/26_pruning.md#quick-revision) · [Product](lectures/26_pruning.md#trace-one-matrix-entry) | Compare risk plus leaf penalty | Use validation to choose the penalty. |
| [27 · Extra Trees](notes/27_extra_trees.md) · [Lecture](lectures/27_extra_trees.md) · [Recall](lectures/27_extra_trees.md#quick-revision) · [Product](lectures/27_extra_trees.md#trace-one-matrix-entry) | Score random candidate masks $B^\top Y$ | Distinguish random thresholds from random labels. |

### Ensembles

| Lesson | Matrix calculation | Practical check |
|---|---|---|
| [28 · Random forests](notes/28_random_forests.md) · [Lecture](lectures/28_random_forests.md) · [Recall](lectures/28_random_forests.md#quick-revision) · [Product](lectures/28_random_forests.md#trace-one-matrix-entry) | Average columns of the prediction matrix | Measure how much the trees agree. |
| [29 · Bagging](notes/29_bagging.md) · [Lecture](lectures/29_bagging.md) · [Recall](lectures/29_bagging.md#quick-revision) · [Product](lectures/29_bagging.md#trace-one-matrix-entry) | Mask predictions by bootstrap omission | Only omitted rows receive out-of-bag estimates. |
| [30 · Pasting](notes/30_pasting.md) · [Lecture](lectures/30_pasting.md) · [Recall](lectures/30_pasting.md#quick-revision) · [Product](lectures/30_pasting.md#trace-one-matrix-entry) | Compare subsets with $C^\top C$ | Check overlap and missing rare classes. |
| [31 · Stacking](notes/31_stacking.md) · [Lecture](lectures/31_stacking.md) · [Recall](lectures/31_stacking.md#quick-revision) · [Product](lectures/31_stacking.md#trace-one-matrix-entry) | Build out-of-fold columns in $Z$ | Keep learned preprocessing inside each base fit. |
| [32 · Voting](notes/32_voting.md) · [Lecture](lectures/32_voting.md) · [Recall](lectures/32_voting.md#quick-revision) · [Product](lectures/32_voting.md#trace-one-matrix-entry) | Average probabilities or one-hot winners | Align classes and check probability calibration. |
| [33 · Gradient boosting](notes/33_gradient_boosting.md) · [Lecture](lectures/33_gradient_boosting.md) · [Recall](lectures/33_gradient_boosting.md#quick-revision) · [Product](lectures/33_gradient_boosting.md#trace-one-matrix-entry) | Fit leaf means to negative gradients | Tune step size with round count. |
| [34 · XGBoost](notes/34_xgboost.md) · [Lecture](lectures/34_xgboost.md) · [Recall](lectures/34_xgboost.md#quick-revision) · [Product](lectures/34_xgboost.md#trace-one-matrix-entry) | Solve a diagonal leaf curvature system | Distinguish split cost from weight shrinkage. |
| [35 · LightGBM](notes/35_lightgbm.md) · [Lecture](lectures/35_lightgbm.md) · [Recall](lectures/35_lightgbm.md#quick-revision) · [Product](lectures/35_lightgbm.md#trace-one-matrix-entry) | Compare winning gains across leaves | Watch the depth of asymmetric branches. |
| [36 · CatBoost](notes/36_catboost.md) · [Lecture](lectures/36_catboost.md) · [Recall](lectures/36_catboost.md#quick-revision) · [Product](lectures/36_catboost.md#trace-one-matrix-entry) | Mask same-category rows by order | Exclude the current target from its feature. |
| [37 · AdaBoost](notes/37_adaboost.md) · [Lecture](lectures/37_adaboost.md) · [Recall](lectures/37_adaboost.md#quick-revision) · [Product](lectures/37_adaboost.md#trace-one-matrix-entry) | Reweight signed mistakes exponentially | Inspect rows that absorb most of the weight. |
| [38 · Histogram boosting](notes/38_histogram_boosting.md) · [Lecture](lectures/38_histogram_boosting.md) · [Recall](lectures/38_histogram_boosting.md#quick-revision) · [Product](lectures/38_histogram_boosting.md#trace-one-matrix-entry) | Apply cumulative sums to bin totals | Coarse bins can hide a good cut. |
| [39 · NGBoost](notes/39_ngboost.md) · [Lecture](lectures/39_ngboost.md) · [Recall](lectures/39_ngboost.md#quick-revision) · [Product](lectures/39_ngboost.md#trace-one-matrix-entry) | Solve a Fisher system for each observation | Evaluate calibration as well as point error. |

### Neural networks

| Lesson | Matrix calculation | Practical check |
|---|---|---|
| [40 · Perceptron](notes/40_perceptron.md) · [Lecture](lectures/40_perceptron.md) · [Recall](lectures/40_perceptron.md#quick-revision) · [Product](lectures/40_perceptron.md#trace-one-matrix-entry) | Update on one nonpositive signed score | Check separability and stopping criteria. |
| [41 · Multilayer perceptron](notes/41_mlp.md) · [Lecture](lectures/41_mlp.md) · [Recall](lectures/41_mlp.md#quick-revision) · [Product](lectures/41_mlp.md#trace-one-matrix-entry) | Propagate errors through the activation mask | Check gradients and inactive units. |
| [42 · RBF networks](notes/42_rbf_network.md) · [Lecture](lectures/42_rbf_network.md) · [Recall](lectures/42_rbf_network.md#quick-revision) · [Product](lectures/42_rbf_network.md#trace-one-matrix-entry) | Turn distances to centers into feature columns | Choose both center count and width. |
| [43 · Extreme learning machines](notes/43_elm.md) · [Lecture](lectures/43_elm.md) · [Recall](lectures/43_elm.md#quick-revision) · [Product](lectures/43_elm.md#trace-one-matrix-entry) | Fit a linear readout on a frozen hidden matrix | Compare seeds while holding folds fixed. |

## Practice questions

### 1. Least squares or ridge?

Suppose $X^\top X=\begin{bmatrix}2&2\\2&2\end{bmatrix}$ and $X^\top y=(6,6)^\top$. Can you recover both slopes uniquely? What if $\lambda=2$ in the summed ridge objective?

<details>
<summary>Show the calculation</summary>

The two least-squares equations both require $w_1+w_2=3$. Adding $2I_2$ gives equations $4w_1+2w_2=6$ and $2w_1+4w_2=6$. Subtraction forces $w_1=w_2$, so each slope is 1. The sum shrinks to 2.

</details>

### 2. Mean prediction or new observation?

A fitted line through the origin has posterior slope variance $1/6$ and observation noise variance 1. Which variance should you report at input 3?

<details>
<summary>Show the calculation</summary>

For the unknown mean response, use $3^2/6=1.5$. A new measurement includes independent noise, so its variance is $1.5+1=2.5$. For Gaussian intervals, multiply the **standard deviation** by the desired normal quantile.

</details>

### 3. Which model uses this row?

Row 7 is present in bootstrap draws A and C, absent from B and D. The four predictions for that row are 5, 8, 4 and 6. Find the out-of-bag prediction and explain how the selection differs from stacking.

<details>
<summary>Show the calculation</summary>

Only B and D qualify, so the answer is $(8+6)/2=7$. In stacking, the inner split determines which fitted version of every base model may predict row 7. Those predictions become features for a learned combiner.

</details>

### 4. Check a backward pass by shape

A batch has 32 observations, seven inputs and five hidden units. The model has one output. If the hidden layer uses $XW^\top$, what shapes should $W$, $\Delta$ and $\nabla_W L$ have?

<details>
<summary>Show the calculation</summary>

$W$ is $5\times7$, so $XW^\top$ and the hidden error matrix $\Delta$ are $32\times5$. The weight gradient $\Delta^\top X$ is $(5\times32)(32\times7)=5\times7$, matching $W$.

</details>

## Further reading

For a longer treatment of least squares, logistic regression, GLMs, generative classifiers and margins, see Part I of Stanford’s [CS229 lecture notes by Andrew Ng, updated by Tengyu Ma](https://cs229.stanford.edu/notes2022fall/main_notes.pdf). The examples and revision questions here are written for this module. The later ensemble lessons also link to their respective papers.

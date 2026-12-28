# 03.6f · Gradient Boosting Machines (GBM)

**Module 03** · Supervised Learning · Syllabus 6f · [Open the notebook](../notebooks/33_gradient_boosting.ipynb)  
**Prerequisite** · [Regression Trees](25_regression_trees.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#boosting-as-a-sequence-of-projections) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Gradient boosting builds a prediction by adding small trees in sequence. Each new tree approximates the direction that would reduce the current loss on the training rows.

**What exactly does the next tree learn from the mistakes of the last one?**

![From an initial mean of 5, a stump suggests −3 for the first two rows and +3 for the last two. A half step changes predictions to 3.5 and 6.5.](../diagrams/33_gradient_boosting.svg)

*Follow one row across the figure. The stump averages the two residuals in its leaf, and only half of that correction enters the new prediction.*

## Each tree learns a correction

A model predicts a delivery time of 20 minutes for every order. Nearby deliveries actually take 12 minutes and distant ones take 32. A second model can learn corrections of −8 and +12. With learning rate $\eta=0.25$, the combined predictions become 18 and 23. The next tree must learn from the remaining errors of −6 and +9.

### Start from the best constant

For squared error the training mean minimizes the initial error. Each stage of boosting adds one small tree $h_m$ to the current predictions $F_{m-1}$.

$$
F_0=\bar y,\qquad F_m(x)=F_{m-1}(x)+\eta h_m(x).\tag{1}
$$

Tree depth determines which interactions a single correction can capture. The learning rate controls how much of that correction to trust. The round count determines how many sequential opportunities the model has to refine the fit.

### Where does the word gradient enter?

The derivative of $\ell(y,F)=\tfrac12(y-F)^2$ with respect to the current prediction is $F-y$. Moving in the opposite direction gives $y-F$. With binary log loss the derivative with respect to the raw log odds is $\sigma(F)-y$. Thus gradient boosting for classification can fit a regression tree to real-valued corrections even when every label is zero or one.

For an ideal learner that fits the full squared-error residual at every step, $r_m=(1-\eta)r_{m-1}$. A shallow tree can fit only part of the residual, so the error generally falls more slowly. Bagging can train its members independently. Boosting needs the current prediction before it builds the next correction.

## Matrix form

Let $f\in\mathbb R^n$ be current scores and $r_i=-\partial\ell(y_i,f_i)/\partial f_i$. Fit a tree to $r$. For a fixed partition, $Z\in\{0,1\}^{n\times L}$ assigns rows to nonempty leaves. The least-squares fit to the gradient has leaf values $w$.

$$
Z^\top Z w=Z^\top r,\quad f_{\rm new}=f+\eta Zw\tag{2}
$$

$$
r=y-f\ \text{for half squared loss},\qquad r=y-\sigma(f)\ \text{for binary log loss}\tag{3}
$$

The tree is a restricted approximation to the negative gradient. Once its groups are chosen, $Z^\top r$ sums corrections per leaf and $Z^\top Z$ gives their counts.

### Compute the next direction in prediction space

Treat the fitted values as coordinates. A first-order expansion of total loss along $h$ gives $L(F+\eta h)\approx L(F)+\eta\sum_i g_i h_i$.

Taking $h=-g$ makes the change $-\eta\|g\|^2$. Approximate this direction by fitting a small regression tree to negative gradients.

For half squared error $g_i=F_i-y_i$, so the targets are residuals.

For a fixed leaf minimize $\sum(r_i-t)^2$ to obtain $t=\bar r$. Shrink the update with $0<\eta\le1$ and repeat.

$$
r_{im}=-\partial_F\ell(y_i,F_{m-1}(x_i)),\quad F_m=F_{m-1}+\eta h_m\tag{4}
$$

## Worked matrix example

$$
f=5\mathbf1_4,\quad r=\begin{bmatrix}-4\\-2\\2\\4\end{bmatrix},\quad Z=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}\tag{5}
$$

$$
2I_2w=\begin{bmatrix}-6\\6\end{bmatrix},\quad w=\begin{bmatrix}-3\\3\end{bmatrix},\quad f+0.5Zw=\begin{bmatrix}3.5\\3.5\\6.5\\6.5\end{bmatrix}\tag{6}
$$

For $y=(1,3,7,9)^\top$, squared error falls from 40 to 13. Recompute the gradient using these new predictions. With other losses, an additional line search or leaf optimization may refine the step.

### Compute the next target

Subtract the updated predictions from the original labels. The next residual vector is $(-2.5,-0.5,0.5,2.5)^\top$. Keeping the same partition would give new leaf means $-1.5$ and $1.5$. The next tree is allowed to choose another partition if it fits those residuals better.

## Boosting as a sequence of projections

At one stage of squared-error boosting, $r=y-f$ and the new tree predicts $\hat r=P_Zr$ where $P_Z=Z(Z^\top Z)^{-1}Z^\top$. Hold the partition fixed for this calculation. The next residual is

$$
r_{\rm new}=r-\eta P_Zr=(I-P_Z)r+(1-\eta)P_Zr.\tag{7}
$$

The two summands are orthogonal since $P_Z^\top=P_Z$ and $P_Z^2=P_Z$. Squaring both sides and subtracting from the previous squared error gives

$$
\|r\|^2-\|r_{\rm new}\|^2
=\big[1-(1-\eta)^2\big]\|P_Zr\|^2
=\eta(2-\eta)\|P_Zr\|^2.\tag{8}
$$

In the example $P_Zr=(-3,-3,3,3)^\top$, with squared norm 36. For $\eta=1/2$ the reduction is $(1/2)(3/2)(36)=27$. The remaining squared error is $40-27=13$. This calculation explains why a stage that fits some residual signal reduces training error for $0<\eta<2$.

If the same partition is reused forever, $P_Zr$ shrinks by the factor $1-\eta$ per step, while the perpendicular component stays unchanged. A different split is needed to remove it. For a different loss, the projection is onto a negative gradient and the exact squared-error identity need not hold.

### Trace one matrix entry

![Find the corrections for the two leaves. Routing Zᵀ (2 by 4) times Residual r (4 by 1) gives Leaf totals (2 by 1). Row 1, column 1 gives −6.](../diagrams/matrix/33_gradient_boosting.svg)

The first two errors sum to −6. Divide by their count to get the stump value −3, then apply the learning rate.

## Further analysis

**When does a weak correction actually improve the loss?**

Given a residual vector and a candidate correction, derive the best scalar step for squared error. Determine the full interval of positive steps that help.

Let $r=y-F$ and let $h\ne0$ be the candidate vector of fitted corrections. Changing the prediction to $F+ah$ changes half-sum loss by

$$
J(a)-J(0)=-a\,r^\top h+\tfrac12a^2 h^\top h,\qquad a^*=\frac{r^\top h}{h^\top h}.\tag{9}
$$

Differentiate in $a$ to obtain $-r^\top h+a h^\top h$. The curvature $h^\top h>0$ gives a unique minimum with $(r-a^*h)^\top h=0$. Factoring the loss change as $(h^\top h)a(a-2a^*)/2$ shows that a positive step helps exactly when $0<a<2a^*$. If $r^\top h\le0$, no positive step helps. For $r=(3,1,-1)^\top$ and $h=(1,1,0)^\top$, the best step is $4/2=2$.

**Implementation problem.** Use residuals 3, 1 and minus 1 and a correction of 1, 1 and 0. Compare no step, the best step, and a step twice as large.

[Companion problem set](../notebooks/33_gradient_boosting.ipynb) · [Study note](../notes/33_gradient_boosting.md#problems)

**Connection to [XGBoost](34_xgboost.md).** Interpret the best step as a ratio of a first derivative to curvature for a squared loss.

## Quick revision

**What to remember.** Boosting fits negative gradients stage by stage. Squared loss makes these ordinary residuals.

**Recall.** What is the best squared error achievable by repeatedly using just this partition?

<details>
<summary>Check your answer</summary>

The two groups can converge to their respective means 2 and 8. Their within-group squared errors total 4. Further improvement requires distinguishing rows within at least one group.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/33_gradient_boosting.ipynb)

## Notebook experiment

Reuse the same two leaves for six rounds. Will the squared error reach zero?

<details>
<summary>How to interpret the experiment</summary>

The two groups approach predictions 2 and 8. Four units of squared error remain within the leaves. Further rounds using these same groups cannot distinguish the two rows in either leaf. New splits could.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

Keep the selected columns in their original units. Estimate initial mean and residual trees using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Find where extra rounds stop reducing validation error. Keep the learning rate fixed for this comparison.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider additive sums of regression trees. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

With $B$ rounds and tree cost $T$, training costs $O(B(T+n))$ and stores $B$ trees plus $O(n)$ fitted values. Sequential updates accumulate. Inspect validation loss by stage to stop before fitting noise. Consider robust loss for outliers.

## Check your understanding

1. Derive the negative gradient for binary logistic loss in raw score space.
2. Halve the learning rate and double the number of stages. Compare the validation scores. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

For $\ell=\log(1+e^F)-yF$ the derivative is $\sigma(F)-y$. The negative gradient is the observed label minus the current probability, $y-\sigma(F)$.

</details>

[Compare with XGBoost](34_xgboost.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

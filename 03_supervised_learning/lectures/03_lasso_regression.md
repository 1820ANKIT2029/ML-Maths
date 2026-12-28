# 03.1c · Lasso Regression (L1)

**Module 03** · Supervised Learning · Syllabus 1c · [Open the notebook](../notebooks/03_lasso_regression.ipynb)  
**Prerequisite** · [Ridge Regression (L2)](02_ridge_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#check-a-lasso-solution-without-running-the-optimizer) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Choose a sparse linear predictor. The absolute-value penalty makes a whole interval of weak feature signals map to exactly zero.

**What can make an irrelevant coefficient exactly zero?**

![For a feature with mean square one and penalty 0.5, lasso is flat at zero for alignments between −0.5 and 0.5. Ridge crosses zero at just one point.](../diagrams/03_lasso_regression.svg)

*Inside the shaded interval, moving the coefficient away from zero costs at least as much as it saves in fitting error.*

## How a coefficient disappears

Imagine predicting electricity demand from temperature and dozens of weak sensor readings. A small coefficient still requires you to collect its feature. Lasso can produce a model that uses only a subset of the sensors.

Fit one coefficient at a time. Temporarily remove column $j$ from the prediction. The remaining error $r=y-Xw+x_jw_j$ is the target this column must explain. If its values have little alignment with that error, using the column may cost more than it saves.

### Compare the slopes at zero

Let $a=x_j^\top x_j/n$ measure the column's mean squared size and $c=x_j^\top r/n$ its alignment with the residual. Expanding $\|r-x_j t\|^2/(2n)$ and dropping terms independent of $t$ gives

$$
q(t)=\tfrac12 at^2-ct+\lambda|t|.\tag{1}
$$

The absolute value has a corner. Immediately to the left the derivative is $-c-\lambda$. Immediately to the right it is $-c+\lambda$. A minimum lies at the corner if the left derivative is nonpositive and the right one nonnegative. That requires $-\lambda\le c\le\lambda$.

| Alignment | Chosen coefficient | Reason |
|---|---|---|
| $c<-\lambda$ | $(c+\lambda)/a$ | A negative move reduces loss |
| $-\lambda\le c\le\lambda$ | $0$ | Neither direction improves the objective |
| $c>\lambda$ | $(c-\lambda)/a$ | A positive move reduces loss |

Ridge has a smooth penalty with zero derivative at the origin. Lasso charges a nonzero amount per unit as soon as a coefficient starts moving. That difference creates sparsity. When columns are correlated, revisit each one after the others change. A zero coefficient at one iteration need not stay zero.

## Matrix form

Let $X\in\mathbb R^{n\times d}$ have columns $x_j$ and center the data when fitting an unpenalized intercept. The formulas below use centered data or a fixed zero intercept. The residual excluding feature $j$ is $r_j=y-Xw+x_jw_j$. Write $S_\lambda(c)=\mathrm{sign}(c)\max(|c|-\lambda,0)$.

$$
J=\tfrac1{2n}\|y-Xw\|_2^2+\lambda\|w\|_1\tag{2}
$$

$$
w_j\leftarrow\frac{S_\lambda(x_j^\top r_j/n)}{x_j^\top x_j/n}\tag{3}
$$

Holding all other weights fixed turns the full objective into $at^2/2-ct+\lambda|t|$ plus a constant. Here $a=x_j^\top x_j/n>0$ and $c=x_j^\top r_j/n$. The slopes on either side of zero straddle zero when $|c|\le\lambda$.

### Derive the coordinate update

On centered data hold the other coefficients fixed and set $r=y-\sum_{k\ne j}x_k w_k$ using column vectors. Expanding gives $a_jt^2/2-c_jt+\lambda|t|$ plus a constant, where $a_j=x_j^\top x_j/n>0$ and $c_j=x_j^\top r/n$.

For $t>0$, solve $a_jt-c_j+\lambda=0$. For $t<0$, reverse the penalty sign.

At zero the subgradient interval $[-c_j-\lambda,-c_j+\lambda]$ contains zero exactly when $|c_j|\le\lambda$. Combining gives $S_\lambda(c)=\operatorname{sign}(c)\max(|c|-\lambda,0)$. Cycling these exact updates minimizes a convex objective.

## Worked matrix example

$$
X=\begin{bmatrix}-1&1\\1&1\end{bmatrix},\quad y=\begin{bmatrix}-1.75\\2.25\end{bmatrix},\quad X^\top X/2=I_2\tag{4}
$$

$$
X^\top y/2=\begin{bmatrix}2\\0.25\end{bmatrix}\quad\Longrightarrow\quad S_{0.5}(X^\top y/2)=\begin{bmatrix}1.5\\0\end{bmatrix}\tag{5}
$$

Here the intercept is fixed at zero and the columns are orthogonal. Thresholding once solves the problem. With correlated columns each update changes other residuals, so cycle over coordinates until convergence.

<details>
<summary>Check the arithmetic with scalar equations</summary>

Take two orthogonal columns $(-1,1)$ and $(1,1)$ with a fixed zero intercept and $y=(-1.75,2.25)$. Both $a_j=1$, and $c=(2,0.25)$. At $\lambda=0.5$ the solution is $(1.5,0)$. The second column is constant here just to simplify the arithmetic.

</details>

## Check a lasso solution without running the optimizer

A coordinate update explains how to get a coefficient. A simultaneous optimality test tells us when we can stop. Put $r=y-Xw$. For a perturbation $u$, the differentiable part of the loss changes by

$$
-\frac{u^\top X^\top r}{n}+\frac{\|Xu\|^2}{2n}.\tag{6}
$$

At an active coordinate the derivative of $|w_j|$ is its sign. At zero any supporting slope between $-1$ and 1 is valid because $|t|\ge st$ whenever $|s|\le1$. Thus the convex objective is minimized exactly when there exists a vector $s$ satisfying

$$
\frac{X^\top r}{n}=\lambda s,\qquad
s_j\in
\begin{cases}
\{\operatorname{sign}(w_j)\} & w_j\ne0,\\
[-1,1] & w_j=0 .
\end{cases}\tag{7}
$$

For the two-column example $Xw=(-1.5,1.5)^\top$ and $r=(-0.25,0.75)^\top$. The figure computes $X^\top r=(1,0.5)^\top$. Divide by two to obtain $(0.5,0.25)^\top$. The active first weight meets the positive threshold exactly. The second lies strictly inside the allowed interval, so zero is optimal.

**Boundary case.** Equality at the threshold alone does not prove that a coefficient is nonzero. With duplicate features different optimal allocations may produce the same fitted values. Check the signs of the active set as well as the inequalities on the others.

### Trace one matrix entry

![A residual test for sparsity. Xᵀ (2 by 2) times Residual r (2 by 1) gives Xᵀr (2 by 1). Row 2, column 1 gives 1/2.](../diagrams/matrix/03_lasso_regression.svg)

Divide the highlighted result by n = 2. Its magnitude is below 0.5, so the second coefficient may stay zero.

## Further analysis

**Can two lasso solutions disagree about which feature matters?**

For $X=[x,x]$ with $x^\top x/n=1$, $y=3x$, zero intercept and $\lambda=1$, which pairs of coefficients minimize the objective?

For a given coefficient sum $s=w_1+w_2$, the prediction is $sx$. The least possible penalty is $|s|$ by the triangle inequality, attained by $(s,0)$. Write $a=x^\top x/n>0$ to retain the feature scale through the calculation.

$$
\min_{w_1+w_2=s}J(w)
=\frac{\|(3-s)x\|^2}{2n}+|s|
=\frac{a}{2}(3-s)^2+|s|.\tag{8}
$$

For $s<0$ the derivative $a(s-3)-1$ is negative. At zero the right derivative is $1-3a$. If this is nonnegative, zero is optimal. Otherwise solve $a(s-3)+1=0$ on the positive half-line. Thus $\hat s=\max(3-1/a,0)$. All optimal pairs attain equality in the triangle inequality, giving $(t,\hat s-t)$ for $0\le t\le\hat s$.

| Scaling | $a$ | Optimal sum | What happens when there are two rows? |
|---|---|---|---|
| Unit mean square, $x^\top x/n=1$ | $1$ | $2$ | $(2,0)$, $(1,1)$ and $(0,2)$ all predict $2x$. |
| Unit length, $x^\top x=1$ | $1/n$ | $\max(3-n,0)$ | The optimum is $1$. The objective is $2$ at $(1,0)$ and $2.25$ at $(2,0)$. |

The two normalizations change the size of the residual term relative to the fixed penalty. Repeating every data row leaves the mean-square objective unchanged unless you also rescale the feature.

**Implementation problem.** Construct three minimizers with different supports. Check fitted values and objectives, then try one pair with opposite signs.

[Companion problem set](../notebooks/03_lasso_regression.ipynb) · [Study note](../notes/03_lasso_regression.md#problems)

**Connection to [Elastic Net Regression](04_elastic_net.md).** What happens to the possible coefficient splits when even a small quadratic penalty is added?

## Quick revision

**What to remember.** A coordinate update returns zero when the **partial** alignment satisfies $|x_j^\top r_j/n|\le\lambda$. At a solution the **full** residual $r=y-Xw$ gives $|x_j^\top r/n|=\lambda$ for every active coefficient. An inactive coefficient can also meet that equality.

**Recall.** Why can we not generally solve lasso by adding a constant to the diagonal?

<details>
<summary>Check your answer</summary>

The L1 penalty has a corner at zero. Its slope depends on the sign of each coefficient and is set-valued there. A diagonal addition corresponds to a quadratic penalty.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/03_lasso_regression.ipynb)

## Notebook experiment

Take $x_j^\top x_j/n=1$. Which values of the partial alignment $c=x_j^\top r_j/n$ survive a penalty of 0.5?

<details>
<summary>How to interpret the experiment</summary>

The flat portion is a whole interval of exact zeros. Outside that interval lasso subtracts a fixed amount from the magnitude when $a=1$. Ridge instead multiplies every alignment by the same fraction in this plot.

</details>

### From the example to a fitted model

Imagine estimating output from ten sensor readings. The first two measure nearly the same signal, the third contributes independently, and the rest add noise. Coefficient stability and prediction quality can tell different stories.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn sparse coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Count surviving coefficients. Would you trust one selected sensor if the other carries nearly identical information?

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider linear functions with an L1 penalty. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

A dense sweep costs $O(nd)$ time and $O(n+d)$ extra space with cached residuals. Drop zero-norm columns. Correlated features can swap places across folds even when predictions barely change. Compare elastic net before interpreting feature selection.

## Check your understanding

1. Derive the smallest penalty that sets every centered coefficient to zero.
2. Resample the training rows five times. Count how often each sensor survives. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

At the origin every partial residual is $y$. The subgradient condition for every column is $|x_j^\top y/n|\le\lambda$. Thus $\lambda_{\max}=\max_j|x_j^\top y|/n$ is the first penalty making the all-zero vector optimal.

</details>

[Compare with Elastic Net Regression](04_elastic_net.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

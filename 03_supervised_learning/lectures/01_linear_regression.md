# 03.1a Linear Regression

**Module 03** · Supervised Learning · [Open the notebook](../notebooks/01_linear_regression.ipynb)  
**Prerequisite** · [Supervised learning basics](../../01_types_of_learning/README.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-the-fitted-vector-is-a-projection) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Predict a number with a straight line or plane. Least squares chooses the intercept and slopes that minimize the sum of squared vertical errors.

**How much does delivery time change for each extra kilometre?**

![The fitted line predicts 1.5, 4 and 6.5 minutes for three trips that took 2, 3 and 7 minutes. Vertical segments show residuals.](../diagrams/01_linear_regression.svg)

*At 2 km the observed time is one minute below the line. Its residual is −1, and its contribution to squared error is 1.*

## What does the line predict?

A courier records the distance $x$ in kilometres and the elapsed time $y$ in minutes. At dispatch we know the distance but have yet to observe the time. We want a rule for the typical time on another trip.

A straight line says that each extra kilometre adds the same number of minutes. In $\hat y=b+wx$, the slope $w$ has units of minutes per kilometre. The intercept $b$ is the prediction at zero kilometres. It might represent a fixed delay if the line remains reasonable near zero.

### Why square the errors?

A residual $e_i=y_i-(b+wx_i)$ is positive when we predicted too little. Two errors of $+3$ and $-3$ cancel in a sum, even though both trips missed by three minutes. Squaring gives a total of 18. A single error of six minutes costs 36. This explains why an unusually long trip can pull the line toward it.

For a fixed distance let $\mu=E[Y\mid X=x]$. Predict a value $t$ and expand the square around $\mu$.

$$
E[(Y-t)^2\mid x]=E[(Y-\mu)^2\mid x]+2(\mu-t)E[Y-\mu\mid x]+(\mu-t)^2.\tag{1}
$$

The middle term is zero. The first term is variability we cannot remove by changing $t$. The last term is smallest at $t=\mu$. Least squares estimates this conditional mean with a straight line.

### Find the slope before using matrices

Minimize $J=\frac12\sum_i(y_i-b-wx_i)^2$. The half cancels the 2 from differentiating a square. Changing $b$ moves every prediction equally, so

$$
\frac{\partial J}{\partial b}=-\sum_i(y_i-b-wx_i)=0
\ \Longrightarrow\ nb=\sum_i y_i-w\sum_i x_i.\tag{2}
$$

Divide by $n$. Every optimal line must pass through the point $(\bar x,\bar y)$. Write $u_i=x_i-\bar x$ and $v_i=y_i-\bar y$. Substituting $b=\bar y-w\bar x$ leaves a single unknown.

$$
J(w)=\frac12\sum_i(v_i-wu_i)^2,\qquad
J'(w)=-\sum_i u_i v_i+w\sum_i u_i^2.\tag{3}
$$

Set the derivative to zero and divide by $\sum_i u_i^2$. If all distances are identical, the denominator vanishes. We can estimate the mean time at that distance but cannot identify a slope.

| Distance | Time | $u_i$ | $v_i$ | $u_i v_i$ | $u_i^2$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | −1 | −2 | 2 | 1 |
| 2 | 3 | 0 | −1 | 0 | 0 |
| 3 | 7 | 1 | 3 | 3 | 1 |

Read the two rightmost columns vertically. The slope is $5/2$, and the intercept is $4-2(5/2)=-1$. The fitted times are $(1.5,4,6.5)$. The residuals $(0.5,-1,0.5)$ sum to zero even though the fit is imperfect. With multiple features the matrix derivation below imposes one balance equation per column.

## Matrix form

Each of the $n$ rows of $X$ has $d$ features. Prepend a column of ones to get $A=[\mathbf1,X]$ of size $n\times(d+1)$. The first entry of $\theta$ is the intercept. The target $y$ and residual $r$ are $n$-vectors.

$$
\hat y=A\theta,\quad r=y-A\theta,\quad J=\tfrac12 r^\top r\tag{4}
$$

$$
\nabla J=-A^\top r=0\quad\Longrightarrow\quad (A^\top A)\hat\theta=A^\top y\tag{5}
$$

Each coordinate of $A^\top r$ is $\sum_i A_{ij}r_i$. If a column still aligns with the residual, shifting its weight reduces squared error. At the optimum every such inner product vanishes.

### Generalize the line to several features

Append a column of ones to form $\mathbf A=[\mathbf 1,\mathbf X]$ and put the intercept first in $\theta$. Expand half the residual sum of squares into $(\theta^\top A^\top A\theta-2\theta^\top A^\top y+y^\top y)/2$.

Differentiating gives $A^\top A\theta-A^\top y$. The Hessian is positive semidefinite since $v^\top A^\top Av=\|Av\|^2$.

Setting the gradient to zero makes the residual orthogonal to every column. Full column rank makes the solution unique. In one dimension the intercept equation gives $b=\bar y-w\bar x$.

Substitution in the slope equation gives $w=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2}$.

$$
\hat y=b+\mathbf x^\top\mathbf w,\qquad \mathbf A^\top(\mathbf A\hat\theta-\mathbf y)=0\tag{6}
$$

## Worked matrix example

$$
A=\begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix},\quad y=\begin{bmatrix}2\\3\\7\end{bmatrix}\tag{7}
$$

$$
\begin{bmatrix}3&6\\6&14\end{bmatrix}\begin{bmatrix}b\\w\end{bmatrix}=\begin{bmatrix}12\\29\end{bmatrix}\quad\Longrightarrow\quad \hat\theta=\begin{bmatrix}-1\\2.5\end{bmatrix}\tag{8}
$$

Subtract twice the first equation from the second to get $2w=5$. The first gives $b=-1$. At 4 km the row $[1,4]$ gives 9 minutes. Full column rank gives unique coefficients. Use a least-squares solver in code.

<details>
<summary>Check the arithmetic with scalar equations</summary>

For distances $(1,2,3)$ and minutes $(2,3,7)$ the means are $2,4$. Centered products sum to $2+0+3=5$ and squared distances sum to $2$. Thus $w=2.5$, $b=-1$, and at distance 4 the prediction is 9. The negative intercept warns against extrapolating back to zero.

</details>

## Why the fitted vector is a projection

View $y$ as a point in $\mathbb R^n$, with one axis per **observation**. Every possible fitted vector $A\theta$ lies in the space spanned by the columns of $A$. Here those columns are the constant vector and the distances. The three measured times rarely lie exactly in that plane.

Let $r=y-A\hat\theta$ and perturb the coefficients by an arbitrary vector $u\in\mathbb R^{d+1}$. Expanding the new loss gives an exact identity.

$$
\begin{aligned}
2J(\hat\theta+u)
&=(r-Au)^\top(r-Au)\\
&=r^\top r-2u^\top A^\top r+u^\top A^\top A u.
\end{aligned}\tag{9}
$$

At the normal-equation solution $A^\top r=0$, so any change costs $\|Au\|^2/2\ge0$. This proves global optimality. If $A$ has a null direction, changing the coefficients along it leaves every fitted value unchanged. The fitted vector is unique even then. To select coefficients, write a compact SVD $A=U_r\Sigma_r V_r^\top$ using only positive singular values. Expand $\theta=V_r z+v$ with $A v=0$. Orthogonality splits the squared error into $\|U_r^\top y-\Sigma_r z\|^2+\|(I-U_rU_r^\top)y\|^2$. The first term vanishes at $z=\Sigma_r^{-1}U_r^\top y$. Since $\|\theta\|^2=\|z\|^2+\|v\|^2$, taking $v=0$ uniquely minimizes coefficient norm, giving $A^+y=V_r\Sigma_r^{-1}U_r^\top y$.

### Read the geometry numerically

For the courier example $r=(0.5,-1,0.5)^\top$. Its dot product with the constant column is $0.5-1+0.5=0$. Its dot product with distance is $0.5-2+1.5=0$. These are the two rows of the matrix check in the figure.

For full column rank, write $P=A(A^\top A)^{-1}A^\top$. Then $\hat y=Py$. Multiplying out gives $P^2=P$, so fitting a second time to $\hat y$ changes nothing. In code a QR or SVD solver computes the fit without constructing this $n\times n$ projection.

### A probabilistic interpretation

If the errors are independent $\mathcal N(0,\sigma^2)$, the joint negative log likelihood is $n\log(2\pi\sigma^2)/2+\|y-A\theta\|^2/(2\sigma^2)$. For fixed positive variance, minimizing it gives the same coefficients. The projection argument needed no Gaussian assumption.

### Trace one matrix entry

![Check both normal equations. Aᵀ (2 by 3) times Residual r (3 by 1) gives Aᵀr (2 by 1). Row 2, column 1 gives 0.](../diagrams/matrix/01_linear_regression.svg)

The second entry tests whether changing the slope could improve the fit.

## Further analysis

**Should a noisy trip count as much as a precise one?**

Two trips at the same distance take 10 and 16 minutes. Independent timing errors have variances 1 and 4. Derive a common estimate under Gaussian noise and compare it with ordinary least squares.

Suppose trip $i$ has known error variance $\sigma_i^2>0$. Its Gaussian negative log likelihood contributes $(y_i-a_i^\top\theta)^2/(2\sigma_i^2)$ plus a term independent of the fit. Here $a_i^\top$ is row $i$ of the design $A$. Define the diagonal precision matrix $W$ by $W_{ii}=1/\sigma_i^2$.

$$
J=\tfrac12(y-A\theta)^\top W(y-A\theta),\qquad A^\top WA\hat\theta=A^\top Wy.\tag{10}
$$

To see the second equality, apply ordinary least squares to $W^{1/2}A$ and $W^{1/2}y$. Each row is divided by its standard deviation. At the solution the residual is orthogonal to every design column under the weighted inner product.

For a common mean the design is a column of ones. The precise reading receives four times the weight, so the estimate is $(4\cdot10+16)/5=11.2$. The ordinary mean is 13. Reliability weights describe measurement uncertainty. Weighting observations by proximity to a particular query would instead give a local fit.

**Implementation problem.** Fit the common mean by scaling the design and response. Verify the weighted normal equation and compare both fits under the weighted loss.

[Companion problem set](../notebooks/01_linear_regression.ipynb) · [Study note](../notes/01_linear_regression.md#problems)

**Connection to [IRLS (Iteratively Reweighted Least Squares)](10_irls.md).** Compare fixed measurement precisions with the weights recomputed from a current logistic fit. Which calculation is repeated?

## Quick revision

**What to remember.** Least squares makes the residual orthogonal to every fitted column. An intercept lets the fitted line absorb fixed delays.

**Recall.** Why does the fitted line pass through the sample means?

<details>
<summary>Check your answer</summary>

The first column of $A$ gives $\mathbf1^\top r=0$. Thus $\bar y=b+w\bar x$ for a one-feature fit with an intercept.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/01_linear_regression.ipynb)

## Notebook experiment

If you rotate the line about the sample mean, where will total squared error be smallest?

<details>
<summary>How to interpret the experiment</summary>

The bottom of the bowl is at 2.5 minutes per kilometre. The curve never reaches zero because no single straight line passes through all three points.

</details>

### From the example to a fitted model

Each row represents a journey. Travel time includes a fixed delay and a term proportional to distance. The noise has standard deviation one minute.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{11}
$$

On each training fold, pass the selected columns through unchanged. Fit the intercept and slopes on that fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Compare the systematic error near zero when the fit must pass through the origin.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider affine functions. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{12}
$$

</details>

## Cost and failure modes

Dense QR costs $O(nd^2)$ time and $O(nd)$ storage for $n\ge d$. Forming the normal equations squares the condition number, so use QR or SVD. Curved residuals suggest a missing transformation. A few extreme distances can dominate the slope.

## Check your understanding

1. Show that residuals sum to zero with an intercept. Does the proof survive removal of that column?
2. Change the fixed delay from four minutes to zero. Does the intercept still help? Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The intercept column is all ones. Its normal equation is $\mathbf1^\top(y-A\hat\theta)=0$, the sum of the residuals. Without it, a fit through the origin to $(1,1),(2,1)$ has slope $3/5$ and residual sum $1/5$.

</details>

[Compare with Ridge Regression (L2)](02_ridge_regression.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

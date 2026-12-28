# 03.1b Ridge Regression (L2)

**Module 03** · Supervised Learning · Syllabus 1b · [Open the notebook](../notebooks/02_ridge_regression.ipynb)  
**Prerequisite** · [Linear Regression](01_linear_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#how-ridge-repairs-a-singular-system) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Shrink slopes toward zero to stabilize a fit when features carry similar information. Ridge keeps correlated features in the model and discourages large opposing weights.

**If two sensors carry almost the same signal, why can a small penalty stabilize their coefficients?**

![Weights 1 and 1 or 101 and −99 give equal predictions for identical probes. A small drift in one probe changes the second prediction much more.](../diagrams/02_ridge_regression.svg)

*Both rules predict 20 when both probes read 10. A drift of 0.1 reveals how differently the rules behave.*

## Why two good sensors can give unstable weights

Suppose two temperature probes report almost the same reading. In the prediction $w_1x_1+w_2x_2$, the pairs $(1,1)$ and $(101,-99)$ give identical predictions when $x_1=x_2$. If probe one drifts by just 0.1, those predictions change by 0.1 and 10.1 respectively. Training error alone can struggle to tell these rules apart.

Ridge adds a cost for large coefficients. The sum of squares is 2 for the first pair and 20,002 for the second. A positive penalty makes the less sensitive solution preferable when both fit equally well.

### Follow one coefficient

Subtract the training means first. With one column $x$ the objective and its derivative are

$$
J(w)=\tfrac12\sum_i(y_i-wx_i)^2+\tfrac\lambda2 w^2,
\quad J'(w)=-\sum_i x_iy_i+w\sum_i x_i^2+\lambda w.\tag{1}
$$

Collect terms in $w$ and set the derivative to zero.

$$
w_\lambda=\frac{\sum_i x_i y_i}{\sum_i x_i^2+\lambda}
=w_{\rm OLS}\frac{\sum_i x_i^2}{\sum_i x_i^2+\lambda}.\tag{2}
$$

The comparison with OLS assumes $\sum_i x_i^2>0$. For $\lambda>0$ the last fraction then lies strictly between zero and one. If every centered input is zero, the ridge slope is zero and the OLS slope is unidentified. A direction with little variation has a small sum of squares and shrinks especially strongly. The singular values $s_j$ below measure variation along independent directions of the design matrix.

### Why accept training error?

For a true slope of 2, an estimate of 3 has squared coefficient error 1. A shrunk estimate of 1.5 has error 0.25. In practice we do not know the true slope. Validation estimates the cost of introducing bias in return for less variation across training samples. Standardize features before comparing penalties so switching metres to centimetres does not change the relative cost of a coefficient.

## Matrix form

Center $X\in\mathbb R^{n\times d}$ and $y\in\mathbb R^n$ on the training rows. The penalty acts on $w\in\mathbb R^d$. The $d\times d$ identity $I_d$ adds $\lambda$ to each diagonal entry of the Gram matrix.

$$
J=\tfrac12\|y-Xw\|_2^2+\tfrac\lambda2 w^\top w\tag{3}
$$

$$
X^\top(Xw-y)+\lambda w=0\quad\Longrightarrow\quad(X^\top X+\lambda I_d)w=X^\top y\tag{4}
$$

Compare with ordinary least squares. Now $X^\top r=\lambda w$, so aligning a feature with the residual is acceptable when improving the fit would require a larger weight. The scale of $\lambda$ here assumes a sum of squares.

### See shrinkage in the principal directions

Center features and targets to leave the intercept unpenalized. Differentiation adds $\lambda w$ to the least squares gradient.

For $\lambda>0$, every nonzero direction has curvature $\|Xv\|^2+\lambda\|v\|^2>0$.

Insert the thin SVD $X=USV^\top$ into the normal equations. Multiplying by $V^\top$ gives $(S^2+\lambda I)V^\top w=SU^\top y$ on the row space. Each coordinate is $s_j u_j^\top y/(s_j^2+\lambda)$.

Relative to least squares, weak directions shrink most because their multiplier is $s_j^2/(s_j^2+\lambda)$.

## Worked matrix example

$$
X=\begin{bmatrix}-1&-1\\1&1\end{bmatrix},\quad y=\begin{bmatrix}-3\\3\end{bmatrix},\quad\lambda=2\tag{5}
$$

$$
\begin{bmatrix}4&2\\2&4\end{bmatrix}w=\begin{bmatrix}6\\6\end{bmatrix}\quad\Longrightarrow\quad w=\begin{bmatrix}1\\1\end{bmatrix}\tag{6}
$$

The two features are identical. Subtracting the equations gives $2(w_1-w_2)=0$, so the solution shares the signal equally. With no penalty any weights summing to 3 fit perfectly. Restore the intercept as $\bar y-\bar x^\top w$.

### Contrast with a single sensor

With centered $x=(-1,1)$ and $y=(-3,3)$ the unpenalized slope is $6/2=3$. At $\lambda=2$ the slope becomes $6/(2+2)=1.5$. The residual sum of squares rises to $2(1.5)^2=4.5$.

## How ridge repairs a singular system

Let $G=X^\top X$. The duplicate probes give $G=\left[\begin{smallmatrix}2&2\\2&2\end{smallmatrix}\right]$. Its two orthonormal directions are $u_+=(1,1)^\top/\sqrt2$ and $u_-=(1,-1)^\top/\sqrt2$. Multiply $G$ by each vector. The first eigenvalue is 4 and the second is 0. The observations contain information about the sum of the weights, but none about their difference.

Adding $2I_2$ changes the eigenvalues to 6 and 2. In these rotated coordinates the two equations become

$$
6u_+^\top w=6\sqrt2,\qquad 2u_-^\top w=0.\tag{7}
$$

Consequently $w_1+w_2=2$ and $w_1-w_2=0$. This gives the same result as elimination and explains the equal weights. In general, for any nonzero $v$,

$$
v^\top(G+\lambda I)v=\|Xv\|^2+\lambda\|v\|^2>0
\quad(\lambda>0).\tag{8}
$$

This proves positive definiteness even for more columns than rows. If $s_{\max}^2$ and $s_{\min}^2$ are the largest and smallest eigenvalues of $G$, the condition number becomes $(s_{\max}^2+\lambda)/(s_{\min}^2+\lambda)$. For the probes it is 3. The penalty improves conditioning while changing the estimate.

**Scaling check.** Minimizing mean half squared error plus $\tau\|w\|^2/2$ gives the same solution as the summed objective with $\lambda=n\tau$. Multiply the entire mean objective by $n$ to see why.

### Trace one matrix entry

![Two identical features and a diagonal penalty. G + 2I (2 by 2) times Weights w (2 by 1) gives Xᵀy (2 by 1). Row 1, column 1 gives 6.](../diagrams/matrix/02_ridge_regression.svg)

The 4 contains the original diagonal entry 2 plus the penalty 2. The cross term stays at 2.

## Further analysis

**How many directions does a ridge fit really use?**

Show that each singular direction contributes a fractional degree of freedom. Evaluate the sum for singular values 3 and 1 and penalty 3.

Use a centered design $X=U\Sigma V^\top$ with singular values $s_j$. Penalize all slopes by $\lambda\|w\|^2/2$ with a half-sum squared loss. Substitution in the fitted vector $Hy$ gives

$$
H=X(X^\top X+\lambda I)^{-1}X^\top=U\operatorname{diag}\left(\frac{s_j^2}{s_j^2+\lambda}\right)U^\top.\tag{9}
$$

Since $H_{ii}=\partial\hat y_i/\partial y_i$, its trace measures total sensitivity to the observed responses. Here it is $9/12+1/4=1$. The fit still uses both directions. An independently fitted, unpenalized intercept adds one further degree of freedom for centered features.

**Implementation problem.** Build the prediction operator by solving a matrix system. Compare its trace with the sum of spectral shrinkage factors.

[Companion problem set](../notebooks/02_ridge_regression.ipynb) · [Study note](../notes/02_ridge_regression.md#problems)

**Connection to [Bayesian Linear Regression](08_bayesian_linear_regression.md).** What choice of prior and noise precisions yields the same spectral shrinkage?

## Quick revision

**What to remember.** Ridge shrinks weakly measured directions most. Large shrinkage can also remove useful signal.

**Recall.** Why does adding a positive diagonal fix singularity?

<details>
<summary>Check your answer</summary>

For any nonzero $v$, the new quadratic form is $\|Xv\|^2+\lambda\|v\|^2>0$ when $\lambda>0$. No direction has zero curvature.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/02_ridge_regression.ipynb)

## Notebook experiment

Hold the sensor data fixed. How do the two fitted coefficients change as the penalty grows?

<details>
<summary>How to interpret the experiment</summary>

The sum can stay close to 2 while the two individual weights change dramatically. At the largest penalties even the shared signal starts to shrink. Stable predictions alone give little evidence that either individual coefficient is reliable.

</details>

### From the example to a fitted model

Imagine estimating output from ten sensor readings. The first two measure nearly the same signal, the third contributes independently, and the rest add noise. Coefficient stability and prediction quality can tell different stories.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn shrunk coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Watch how much the training error grows as the penalty increases. Inspect the final coefficients for the two related sensors.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider linear functions with an L2 penalty. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

A dense primal solve costs $O(nd^2+d^3)$ time and $O(d^2)$ extra space. Scale features inside each fold so units do not set the penalty. If both errors rise, reduce shrinkage or add nonlinear features.

## Check your understanding

1. Prove that two identical columns receive equal weights for positive penalty.
2. Increase the noise in the second sensor. Track the difference between the two sensor coefficients. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

For two identical columns the prediction depends only on $s=w_1+w_2$. The penalty includes $w_1^2+w_2^2=(s^2+(w_1-w_2)^2)/2$, minimized at $w_1=w_2=s/2$ for fixed $s$.

</details>

[Compare with Lasso Regression (L1)](03_lasso_regression.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

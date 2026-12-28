# 03.4b · Support Vector Regression (SVR)

**Module 03** · Supervised Learning · Syllabus 4b · [Open the notebook](../notebooks/20_svr.ipynb)  
**Prerequisite** · [Support Vector Machines (SVM)](19_svm.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#derive-the-dual-for-a-tube-with-two-sides) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Support vector regression fits a function with a tolerance band. A prediction inside the band costs nothing in the data-fitting term. Outside, the cost grows linearly with the excess error.

**What if an error smaller than a measurement tolerance costs nothing?**

![At three inputs the predictions are 1.1, 1.5 and 3. The first observation lies inside the tolerance band, the second on its edge and the third 0.5 above the band.](../diagrams/20_svr.svg)

*The three absolute errors are 0.1, 0.5 and 1.0. With a tolerance of 0.5, the corresponding losses are 0, 0 and 0.5.*

## Decide which errors are worth correcting

Suppose a scale rounds mass to the nearest gram. A model that tries to explain every tenth of a gram may fit measurement noise. Support vector regression (SVR) draws a band of tolerance $\epsilon$ above and below the predicted curve. Errors inside this tube cost zero in the training loss.

For residual $r=y-f(x)$ the loss is

$$
L_\epsilon(r)=
\begin{cases}
-r-\epsilon & r<-\epsilon,\\
0 & |r|\le\epsilon,\\
r-\epsilon & r>\epsilon.
\end{cases}\tag{1}
$$

At $\epsilon=0.5$, a residual of 0.8 costs 0.3. Doubling that residual to 1.6 gives 1.1. Only the excess over the tolerance counts. Away from the two corners, the derivative with respect to the prediction is either zero, $-1$ or $+1$. Large errors therefore have a different influence than under squared loss.

### Three decisions with different meanings

The tube width is measured in target units. The parameter $C$ sets how strongly the model pays for excess residuals. For a radial kernel, $\gamma$ controls the input distance over which an example influences the curve. Changing the target units requires reconsidering $\epsilon$. Changing input units affects distances and therefore the kernel.

A support vector may lie on the edge of the tube with zero excess loss. The tube is a training tolerance, with no promised coverage percentage for future observations.

## Matrix form

Let $\Phi\in\mathbb R^{n\times m}$ hold feature rows and let $w$ be an $m$-vector. For an ordinary linear fit $\Phi=X$. Absolute values and positive parts act on each element of the residual vector $r$.

$$
r=y-\Phi w-b\mathbf1_n,\qquad L_\epsilon=[|r|-\epsilon\mathbf1_n]_+\tag{2}
$$

$$
\min_{w,b}\ \tfrac12 w^\top w+C\mathbf1_n^\top L_\epsilon\tag{3}
$$

The positive and negative violations are $[r_i-\epsilon]_+$ and $[-r_i-\epsilon]_+$. At most one can be positive. Adding them gives the entrywise tube loss.

### Derive the loss from two slack variables

For a linear predictor in feature space let $r_i=y_i-w^\top\phi_i-b$. The two tube constraints $r_i\le\epsilon+\xi_i$ and $-r_i\le\epsilon+\xi_i^*$ require nonnegative slacks. Minimizing their sum gives $(r_i-\epsilon)_++(-r_i-\epsilon)_+=(|r_i|-\epsilon)_+$ for $\epsilon\ge0$. Outside the tube the derivative in $w$ is $-\operatorname{sign}(r_i)\phi_i$ for the loss alone. Inside it is zero. Stationarity therefore expresses $w$ as a combination of examples on or outside the tube, enabling kernels.

$$
J=\tfrac12\|w\|^2+C\sum_i(|y_i-f(x_i)|-\epsilon)_+\tag{4}
$$

## Worked matrix example

$$
y=\begin{bmatrix}1\\2\\4\end{bmatrix},\quad \hat y=\begin{bmatrix}1.1\\1.5\\3\end{bmatrix},\quad r=\begin{bmatrix}-0.1\\0.5\\1\end{bmatrix}\tag{5}
$$

$$
L_{0.5}=\begin{bmatrix}0\\0\\0.5\end{bmatrix},\qquad \mathbf1_3^\top L_{0.5}=0.5\tag{6}
$$

The second residual sits exactly on the tube and contributes zero. Only the last row contributes to the loss sum. In a kernel fit the learned function can be written $f(x)=\sum_i(\alpha_i-\alpha_i^*)k(x_i,x)+b$.

<details>
<summary>Check the arithmetic with scalar equations</summary>

For targets $(1,2,4)$ and fitted values $(1.1,1.5,3)$ the absolute errors are $(.1,.5,1)$. With $\epsilon=.5$ the losses are $(0,0,.5)$. With $\epsilon=0$ they sum to 1.6.

</details>

## Derive the dual for a tube with two sides

Let $\alpha,\alpha^*\ge0$ multiply the constraints $r\le\epsilon\mathbf1+\xi$ and $-r\le\epsilon\mathbf1+\xi^*$. Define $v=\alpha-\alpha^*$. In the Lagrangian the terms involving the residual are $v^\top(y-\Phi w-b\mathbf1)$. Differentiating in $w$ and $b$ gives

$$
w=\Phi^\top v,\qquad \mathbf1^\top v=0.\tag{7}
$$

The slack coefficients are $C-\alpha_i$ and $C-\alpha_i^*$. Minimizing over nonnegative slacks is finite only if $\alpha_i,\alpha_i^*\le C$. Substitute the stationary weight. The terms $\|w\|^2/2-v^\top\Phi w$ become $-v^\top K v/2$ for $K=\Phi\Phi^\top$. The dual maximizes

$$
y^\top v-\epsilon\mathbf1^\top(\alpha+\alpha^*)-\tfrac12 v^\top K v.\tag{8}
$$

Both tube inequalities can be made strict with sufficiently large positive slacks. Convexity and this strict feasibility give strong duality.

For $\epsilon>0$, decreasing both multipliers at one row by the same positive amount leaves $v$ unchanged and improves the objective whenever both were positive. Hence the sum penalty reduces to $\epsilon\|v\|_1$ at an optimum. The remaining constraints are $\mathbf1^\top v=0$ and $|v_i|\le C$. A query receives score $K_*v+b\mathbf1$.

A row with $|r_i|<\epsilon$ has two slack inequalities that are both strict at zero slack. Complementary slackness forces its multipliers to vanish. A row on the tube can have zero loss and still help determine the fit.

### Trace one matrix entry

![Sum only the excess errors. Ones row (1 by 3) times Tube losses (3 by 1) gives Total loss (1 by 1). Row 1, column 1 gives 1/2.](../diagrams/matrix/20_svr.svg)

The second residual lies on the boundary. It contributes zero to this sum even though a boundary point can be a support vector.

## Further analysis

**When does an entire interval of predictions minimize the tube loss?**

Fit a constant to responses 1 and 5 with an unpenalized intercept. Find all optimal constants for tube widths one and three.

For a constant $b$ each loss is the distance from $b$ to an interval $I_i=[y_i-\epsilon,y_i+\epsilon]$. For disjoint intervals, let $u_i$ be a closest point in $I_i$ to $b$. The triangle inequality gives $|b-u_1|+|b-u_2|\ge |u_1-u_2|\ge 4-2\epsilon$. Equality holds exactly on the closed gap between the two intervals. If they overlap, both losses vanish exactly on the intersection. Thus the minimum summed distance is

$$
\min_b\sum_{i=1}^2\operatorname{dist}(b,I_i)=\max(0,4-2\epsilon).\tag{9}
$$

For width one the intervals touch the gap at 2 and 4. Any point between them has loss two. For width three they overlap on $[2,4]$, giving zero loss there. The same minimizers can have different training losses.

**Implementation problem.** Evaluate summed epsilon-insensitive loss on a grid. Compare the optimal endpoints and the minimum for each width.

[Companion problem set](../notebooks/20_svr.ipynb) · [Study note](../notes/20_svr.md#problems)

**Connection to [Regression Trees](25_regression_trees.md).** When the tube width is zero, which leaf estimator minimizes the same absolute-error criterion?

## Quick revision

**What to remember.** The tube defines which residuals incur a training penalty. RMSE still counts every residual.

**Recall.** If every residual lies inside the tube, must the whole objective be zero?

<details>
<summary>Check your answer</summary>

Only the loss term must vanish. Nonzero feature weights still contribute $\|w\|^2/2$. The tube width is measured in units of the target.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/20_svr.ipynb)

## Notebook experiment

Compare the penalty for a measurement error near zero and for a very large error.

<details>
<summary>How to interpret the experiment</summary>

Only the SVR loss is flat throughout the central interval. Beyond the tube it grows linearly. The later lab selects by RMSE, so even errors the training loss ignores still affect evaluation.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn support vectors and dual weights using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Compare support counts as the tube widens. Selection uses RMSE so large deviations remain visible.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider kernel expansions with an insensitive tube. Use epsilon-insensitive absolute loss. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

Dense kernel storage is $O(n^2)$ with a full Gram matrix. Building it takes $O(n^2d)$ and optimization adds solver-dependent work. Prediction with $s$ RBF support vectors takes $O(sd)$. Scale inputs and choose tolerance in target units. Large tubes can hide important deviations.

## Check your understanding

1. Compute each loss after doubling both targets and fits. How must epsilon change to preserve tube membership?
2. Double the target scale and tolerance together. Investigate whether C also needs to change. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The new absolute errors are $(.2,1,2)$. Keeping tolerance .5 gives $(0,.5,1.5)$. Doubling it to 1 restores the same tube membership and gives losses $(0,0,1)$.

</details>

[Compare with Kernel Ridge Regression](22_kernel_ridge.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

# 03.1g · Polynomial Regression

**Module 03** · Supervised Learning · Syllabus 1g · [Open the notebook](../notebooks/07_polynomial_regression.ipynb)  
**Prerequisite** · [Linear Regression](01_linear_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#a-rank-test-for-extrapolation) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Fit a curve by giving a linear model powers and products of its inputs. The features are nonlinear in the inputs, but the weights still enter linearly.

**How can a linear solver learn a bend in a response curve?**

![Three polynomials pass through the same observations at −1, 0 and 1. At 2 their predictions are 5, 11 and 17.](../diagrams/07_polynomial_regression.svg)

*The cubic term x³ − x vanishes at every measured input. At 2 it contributes 6, so the training rows cannot decide which extension to use.*

## Curved predictions from a straight-line solver

A production line has an ideal temperature. Defects increase when it runs too cold or too hot. A model with one fixed slope cannot describe both sides of this curve. Give the model a second input, the square of temperature relative to a reference point.

$$
\hat y=w_0+w_1x+w_2x^2,\qquad
\frac{d\hat y}{dx}=w_1+2w_2x.\tag{1}
$$

The slope now changes with $x$. When $w_2>0$ the minimum occurs at $x=-w_1/(2w_2)$. For $w=(1,1,2)$ this is $-0.25$. The equation is still linear in the unknown weights. Computing $x^2$ happens before fitting.

### What the solver actually sees

| Original input | Constant | Linear term | Square |
|---:|---:|---:|---:|
| −1 | 1 | −1 | 1 |
| 0 | 1 | 0 | 0 |
| 1 | 1 | 1 | 1 |

A linear solver treats these three columns like ordinary features. For two inputs $u,v$ the full degree-two expansion is $(1,u,v,u^2,uv,v^2)$. The interaction $uv$ lets the slope with respect to $u$ depend on $v$.

### Fitting every row still leaves a choice

At the three inputs in the table, $x^3=x$. A cubic design therefore has two identical columns. Adding any multiple of $x^3-x$ leaves every training prediction unchanged. Increasing degree gives more possible curves outside the data. Cross-validation and a penalty help choose among them. In the notebook the scaler acts before expansion and the regression intercept supplies the constant.

## Matrix form

For a scalar input and degree $p$, construct $\Phi\in\mathbb R^{n\times(p+1)}$ with row $[1,x_i,\ldots,x_i^p]$. The output is an $n$-vector. The first column already supplies the intercept.

$$
\hat y=\Phi w,\qquad \min_w\|y-\Phi w\|^2\tag{2}
$$

$$
\Phi^\top\Phi w=\Phi^\top y\tag{3}
$$

Row $i$ computes one polynomial value. Column $j$ stores the values of one power across all observations. The equation for column $j$ forces the residual to be orthogonal to that power.

### Solve for the polynomial coefficients

For a quadratic, stack rows $(1,x_i,x_i^2)$ into $\Phi$. The residual derivative with respect to $w_j$ is $-x_i^j$.

Differentiating the sum of squares gives $-2\sum_i x_i^j(y_i-\sum_k w_k x_i^k)=0$ for each $j$. Stacking yields $\Phi^\top\Phi w=\Phi^\top y$. The curve bends in input space yet is linear in the coefficients. A nonzero degree-$p$ polynomial has at most $p$ distinct roots, so $p+1$ distinct inputs ensure independent columns in one dimension.

$$
\phi(x)=(1,x,\ldots,x^p),\qquad \hat y=\phi(x)^\top w\tag{4}
$$

## Worked matrix example

$$
\begin{bmatrix}1&-1&1\\1&0&0\\1&1&1\end{bmatrix}\begin{bmatrix}w_0\\w_1\\w_2\end{bmatrix}=\begin{bmatrix}2\\1\\4\end{bmatrix}\quad\Longrightarrow\quad w=\begin{bmatrix}1\\1\\2\end{bmatrix}\tag{5}
$$

$$
\hat y(2)=\begin{bmatrix}1&2&4\end{bmatrix}\begin{bmatrix}1\\1\\2\end{bmatrix}=11\tag{6}
$$

The middle row fixes the intercept. Adding and subtracting the outer equations gives the other coefficients. A cubic column would duplicate the linear column on these three inputs, so the cubic fit would be nonunique.

<details>
<summary>Check the arithmetic with scalar equations</summary>

Through $(-1,2),(0,1),(1,4)$ the center fixes $w_0=1$. The outer points give $-w_1+w_2=1$ and $w_1+w_2=3$. Adding yields $w_2=2$, then $w_1=1$. At 2 the curve predicts $1+2+8=11$.

</details>

## A rank test for extrapolation

The value of a polynomial at a new input $t$ is a linear combination of the fitted weights. Can it be uniquely determined when the weights themselves are ambiguous? Extend the example to degree three.

$$
\Phi_3=\begin{bmatrix}1&-1&1&-1\\1&0&0&0\\1&1&1&1\end{bmatrix},
\qquad u=(0,-1,0,1)^\top.\tag{7}
$$

The second and fourth columns coincide. Hence $\Phi_3 u=0$ and every vector $w+\alpha u$ produces the same three fitted values. At a new input the change is

$$
[1,t,t^2,t^3](w+\alpha u)-[1,t,t^2,t^3]w=\alpha(t^3-t).\tag{8}
$$

At $t=2$ this equals $6\alpha$, which is the separation between the example curves when $\alpha$ changes by one. Any two solutions $w,w'$ satisfy $\Phi^\top\Phi(w-w')=0$ by the normal equations. Multiplying by $(w-w')^\top$ gives $\|\Phi(w-w')\|^2=0$. Conversely, adding any null vector preserves all training predictions. A query feature row gives the same prediction under every least-squares solution exactly when it is orthogonal to the null space of the design. Equivalently it belongs to the row space.

**Numerical consequence.** Even with full rank, columns of high powers can become almost linearly dependent. The smallest singular values then describe directions that change training predictions very little. Standardizing the raw feature and controlling the degree reduce the effect of such directions.

### Trace one matrix entry

![A coefficient change invisible on the training rows. Cubic design (3 by 4) times Direction u (4 by 1) gives Change in fit (3 by 1). Row 1, column 1 gives 0.](../diagrams/matrix/07_polynomial_regression.svg)

The cubic and linear terms cancel on all three rows. A new row at x = 2 would give 6 instead of 0.

## Further analysis

**Does changing the origin change the fitted curve?**

Translate a quadratic basis by two units. Prove equality of unpenalized fitted values and explain why a ridge penalty can break the equivalence.

Write $z=x-c$ for a chosen origin $c$. A binomial expansion gives

$$
[1,z,z^2]=[1,x,x^2]\begin{bmatrix}1&-c&c^2\\0&1&-2c\\0&0&1\end{bmatrix}.\tag{9}
$$

The triangular matrix has determinant one, so both designs span the same prediction space. The least-squares projection is identical. The transformation generally changes coefficient lengths, so equal quadratic penalties in the two coordinate systems need not favor the same curve.

**Implementation problem.** Build both design matrices. Recover the basis transformation and compare the two fits on four points.

[Companion problem set](../notebooks/07_polynomial_regression.ipynb) · [Study note](../notes/07_polynomial_regression.md#problems)

**Connection to [Ridge Regression (L2)](02_ridge_regression.md).** How does a change of polynomial coordinates alter the directions that receive the most shrinkage?

## Quick revision

**What to remember.** Polynomial features bend a curve while keeping the readout linear in its weights.

**Recall.** Why does the extra cubic term change extrapolation without changing the training fit?

<details>
<summary>Check your answer</summary>

At $x=-1,0,1$, the value of $x^3-x$ is zero. At $x=2$ it is 6. The observations place no restriction on the coefficient of this extra term.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/07_polynomial_regression.ipynb)

## Notebook experiment

Draw three curves that agree on every measured input. How far apart are they at 2?

<details>
<summary>How to interpret the experiment</summary>

The three predictions at 2 are 5, 11 and 17. Every training error is zero. The spread arises from a modeling choice that these three points cannot resolve.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn polynomial coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Look for the first degree that captures the bend. Check the ends of the plotted range for instability.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider degree-limited polynomials. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

With interactions there are $m=\binom{d+p}{p}$ columns including the constant. For each monomial, add a slack exponent to its $d$ nonnegative exponents to make the total exactly $p$. Placing $d$ separators among $p+d$ slots counts these exponent tuples. Dense QR uses $O(nm^2)$ time for $n\ge m$ and $O(nm)$ storage. Scale inputs and use ridge or orthogonal polynomials if powers nearly coincide. Watch unstable predictions at the edges.

## Check your understanding

1. Construct a cubic that fits the same three examples but predicts 17 at 2.
2. Increase the degree to 15 and inspect the design matrix condition number. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Add $x(x-1)(x+1)$ to the quadratic. It vanishes at all three inputs but adds $2(1)(3)=6$ at 2. The cubic is $1+2x^2+x^3$.

</details>

[Compare with Kernel Ridge Regression](22_kernel_ridge.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

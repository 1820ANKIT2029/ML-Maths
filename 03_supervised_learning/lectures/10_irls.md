# 03.1j · IRLS (Iteratively Reweighted Least Squares)

**Module 03** · Supervised Learning · Syllabus 1j · [Open the notebook](../notebooks/10_irls.ipynb)  
**Prerequisite** · [Generalized Linear Models (GLM)](09_generalized_linear_models.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#derive-irls-for-a-general-mean-function) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Fit a GLM by repeatedly solving weighted least squares problems. In logistic regression each step uses current probabilities to update the targets and the importance of each row.

**Why can repeated weighted straight-line fits train a logistic classifier?**

![Starting from zero log odds, three labels 1, 1, 0 give probabilities of 0.5, curvature weights of 0.25 and working targets 2, 2, −2. The next intercept is 2/3.](../diagrams/10_irls.svg)

*The equal weights make this update an ordinary average of the working targets. The next pass recomputes probabilities and weights at the new intercept.*

## A sequence of easier fitting problems

In ordinary least squares a single linear system identifies the best coefficients. For logistic regression, probabilities depend nonlinearly on the coefficients. Iteratively reweighted least squares (IRLS) uses the current probabilities to build a temporary least squares problem, solves it and repeats.

### Zoom in on one observation

Let $\eta=x^\top w$ be its current log odds and $p=1/(1+e^{-\eta})$ its current probability. For a small change $u$ in log odds, approximate its loss by a quadratic using the slope $p-y$ and curvature $v=p(1-p)$.

$$
\ell(\eta+u)\approx\ell(\eta)+(p-y)u+\tfrac12 vu^2.\tag{1}
$$

Complete the square in $u$. Terms independent of $u$ cannot affect the optimum.

$$
\tfrac12 v\left(u-\frac{y-p}{v}\right)^2+\text{constant}.\tag{2}
$$

Since the new score is $\eta+u$, the temporary target is $z=\eta+(y-p)/v$. Its weight is $v$. A row at $p=0.5$ has curvature 0.25. A row at $p=0.99$ has curvature 0.0099. The smaller weight does not mean a confidently wrong row is harmless. Its temporary target can move very far.

### From one row to a full update

Fit all temporary targets jointly by minimizing $\sum_i v_i(z_i-x_i^\top w_{\rm new})^2$. Multiplying every row of $X$ and $z$ by $\sqrt{v_i}$ turns this into ordinary least squares. The direct Newton form below avoids dividing by tiny $v_i$. Both methods fit the same logistic model when they converge to a finite optimum.

## Matrix form

For $X\in\mathbb R^{n\times d}$ set $\eta=Xw$, $p=\sigma(\eta)$ and $W=\operatorname{diag}(p_i(1-p_i))$ of size $n\times n$. The working response $z$ is an $n$-vector on the log-odds scale.

$$
z=\eta+W^{-1}(y-p),\quad (X^\top WX)w_{\rm new}=X^\top Wz\tag{3}
$$

$$
(X^\top WX)\Delta=X^\top(y-p),\qquad w_{\rm new}=w+\Delta\tag{4}
$$

Multiplying out $Wz=W\eta+y-p$ shows why the second equation works. It avoids dividing by small probabilities when the current classifier is very confident.

### Connect the weighted fit to Newton's method

Let $W$ be the diagonal matrix of weights $v_i$. 

For summed negative log likelihood the gradient is $g=X^\top(p-y)$ and Hessian $H=X^\top WX$. Minimize the local quadratic $g^\top\Delta+\Delta^\top H\Delta/2$ by solving $H\Delta=-g$. Add $Hw$ to both sides to get $Hw_{\rm new}=X^\top(WXw+y-p)$. Factoring out $W$ gives the working response $z$ in the weighted system. The weighted least squares interpretation holds when $0<p_i<1$. A quadratic penalty adds curvature and a corresponding gradient term.

## Worked matrix example

$$
X=\begin{bmatrix}1\\1\\1\end{bmatrix},\quad y=\begin{bmatrix}1\\1\\0\end{bmatrix},\quad w=0,\quad W=\tfrac14 I_3\tag{5}
$$

$$
z=\begin{bmatrix}2\\2\\-2\end{bmatrix},\quad \tfrac34 w_{\rm new}=\tfrac12\quad\Rightarrow\quad w_{\rm new}=2/3\tag{6}
$$

All three probabilities start at 0.5. The first update is the weighted mean of the working responses. Recompute $W$ and $z$ at the new score. The exact intercept here is $\log 2$.

<details>
<summary>Check the arithmetic with scalar equations</summary>

For a single intercept and labels $(1,1,0)$ start at zero. Each probability is $0.5$ and each weight $0.25$. Working responses are $(2,2,-2)$ so their weighted mean is $2/3$. The exact optimum solves $\sigma(w)=2/3$, or $w=\log 2$. One step is close.

</details>

## Derive IRLS for a general mean function

Let $\eta_i=x_i^\top w$, $\mu_i=g^{-1}(\eta_i)$, $s_i=d\mu_i/d\eta_i$ and $V_i=\operatorname{Var}(Y_i\mid x_i)>0$. Use a smooth link with $s_i\ne0$. Use the regular one-parameter exponential family of lesson 09 with fixed dispersion $a>0$. In natural parameter $\theta_i$ the negative log likelihood has derivative $(\mu_i-y_i)/a$, while $d\mu_i/d\theta_i=V_i/a$. Dividing these derivatives gives $(\mu_i-y_i)/V_i$ as the derivative with respect to the mean. Multiplication by $s_i$ gives the derivative with respect to $\eta_i$.

Taking another derivative gives $s_i^2/V_i$ plus a term proportional to $\mu_i-y_i$. The latter has zero conditional expectation. Fisher scoring uses this expected curvature. Put

$$
W_{ii}=s_i^2/V_i,\qquad z_i=\eta_i+(y_i-\mu_i)/s_i.\tag{7}
$$

Then $[W(z-\eta)]_i=s_i(y_i-\mu_i)/V_i$. The scoring equation $X^\top WX\Delta=X^\top W(z-\eta)$ rearranges to the weighted least-squares solve for $w+\Delta$.

For the logistic link $s_i=V_i=p_i(1-p_i)$. For the Poisson log link $s_i=V_i=\mu_i$. In these canonical cases expected curvature equals observed curvature. If a row's weight is small, form the right side without explicitly constructing the potentially huge pseudo-response. A damped step can help if a full update increases loss.

### Trace one matrix entry

![Check the intercept update before dividing. XᵀW (1 by 3) times Working target z (3 by 1) gives Right side (1 by 1). Row 1, column 1 gives 1/2.](../diagrams/matrix/10_irls.svg)

The other side is 3/4 times the new intercept. Dividing 1/2 by 3/4 gives 2/3.

## Further analysis

**Can a Newton step make the fit worse?**

For two opposite binary labels and only an intercept, start at a logit of 5. Show why a full IRLS step overshoots and find a shorter step that lowers the loss.

With opposite labels the optimum probability is one half. For logit $b$ let $p=\sigma(b)$. The negative log likelihood has gradient $2p-1$ and curvature $2p(1-p)$, giving

$$
\Delta=-\frac{2p-1}{2p(1-p)}=-\sinh b.\tag{8}
$$

At $b=5$ the direction is about $-74.2$. The local quadratic approximation is unreliable across that distance. Since the loss is symmetric and increases with $|b|$, any step fraction $a$ satisfying $0<a<10/\sinh(5)$ improves it. Repeated halving first succeeds at $1/8$.

**Implementation problem.** Compute the Newton direction. Halve the step repeatedly until the stable binary loss falls below its starting value.

[Companion problem set](../notebooks/10_irls.ipynb) · [Study note](../notes/10_irls.md#problems)

**Connection to [Linear Regression](01_linear_regression.md).** Identify the design and working response that turn one Newton step into a weighted projection.

## Quick revision

**What to remember.** IRLS fits a new quadratic approximation at each step. Its weights depend on the current probabilities.

**Recall.** Why use the equation for the increment in code?

<details>
<summary>Check your answer</summary>

It avoids explicitly dividing by nearly zero logistic weights. The remaining curvature matrix may still need damping or a penalty if it is nearly singular.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/10_irls.ipynb)

## Notebook experiment

Do the weighted least squares and Newton updates really agree away from the starting point?

<details>
<summary>How to interpret the experiment</summary>

The temporary targets can fall outside the interval from zero to one because they are targets for log odds. The equality check compares two ways to compute the same next coefficient, before convergence.

</details>

### From the example to a fitted model

A binary outcome depends on two measurements through linear log odds. Drawing random labels makes even the true decision rule imperfect.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn logistic coefficients and curvature using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Newton-CG solves the curvature system iteratively. Inspect iteration counts and how regularization changes performance.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider logistic models fitted by Newton iterations. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

Dense Newton steps cost $O(nd^2+d^3)$ time and $O(nd+d^2)$ memory. Multiply rows by weights without storing a diagonal matrix. Use the direct gradient form for near-zero weights. Damping or ridge helps when curvature vanishes.

## Check your understanding

1. Derive the second step for the intercept and compare its error with the first.
2. Print the gradient norm after each Newton step on the tiny example. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

With $p=\sigma(2/3)$ the next intercept is $2/3+(2-3p)/(3p(1-p))\approx0.69303$. Its error relative to $\log 2$ is about $0.00011$, down from about $0.02648$.

</details>

[Compare with Logistic Regression](05_logistic_regression.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

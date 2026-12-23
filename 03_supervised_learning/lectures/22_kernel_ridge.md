# 03.4d · Kernel Ridge Regression

**Module 03** · Supervised Learning · Syllabus 4d · [Open the notebook](../notebooks/22_kernel_ridge.ipynb)  
**Prerequisite** · [Ridge Regression (L2)](02_ridge_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-a-small-kernel-eigenvalue-produces-strong-shrinkage) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Kernel ridge regression fits a smooth function by solving one linear system over training examples. The penalty controls which directions in the target vector survive.

**How does ridge regression work with infinitely many implicit features?**

![When two training inputs have similarity 0.5, the shared target direction has eigenvalue 1.5 and retains more signal than the opposing direction with eigenvalue 0.5.](../diagrams/22_kernel_ridge.svg)

*At a penalty of 0.5, equal targets retain 75% of their magnitude. Opposite targets retain 50%.*

## Predict with a weighted sum of similarities

Suppose a device was tested at 30 settings and you expect nearby settings to produce similar outputs. Center a smooth bump at each training input. Give each bump a signed coefficient and add the contributions at the query.

$$
f(x)=\sum_{i=1}^n\alpha_i k(x_i,x).\tag{1}
$$

A coefficient can be negative even if every kernel value is positive. The coefficients need not sum to one. This differs from a local weighted average of observed targets. All coefficients are chosen together to explain the responses while controlling the complexity of the function.

### What gets penalized?

Write $K$ for the matrix of pairwise kernel values. At the training points the predictions are $K\alpha$. If $w=\Phi^\top\alpha$ for feature matrix $\Phi$, then $\|w\|^2=\alpha^\top K\alpha$. The objective in terms of the coefficients is therefore

$$
\|y-K\alpha\|^2+\lambda\alpha^\top K\alpha.\tag{2}
$$

A plain ridge fit on columns of $K$ would instead penalize $\alpha^\top\alpha$. The distinction matters when nearby bumps overlap.

### Which variations survive?

For a direction $u$ satisfying $Ku=su$, the fitted response to target $u$ is $K(K+\lambda I)^{-1}u=su/(s+\lambda)$. With $s=0.5$ and $\lambda=0.5$, only half the target variation survives. The kernel determines the directions. The penalty controls how much they shrink.

## Matrix form

For $n$ examples let $\Phi$ contain the feature rows and $K=\Phi\Phi^\top\in\mathbb R^{n\times n}$. Let $K_*$ contain similarities from $q$ new inputs to the $n$ training inputs. With a positive penalty, the dual system is nonsingular even if $K$ is singular.

$$
\min_w\|y-\Phi w\|^2+\lambda\|w\|^2,\qquad w=\Phi^\top\alpha\tag{3}
$$

$$
(K+\lambda I_n)\alpha=y,\qquad \hat y_*=K_*\alpha\tag{4}
$$

The identity $(\Phi^\top\Phi+\lambda I)\Phi^\top=\Phi^\top(K+\lambda I)$ turns the feature-space equations into a solve with one unknown per training example.

### Move the linear system into sample space

Use squared residual sum plus $\lambda\|w\|^2$ with feature rows $\Phi$. The first-order equation is $(\Phi^\top\Phi+\lambda I)w=\Phi^\top y$.

Substitute $w=\Phi^\top\alpha$. Moving $\Phi^\top$ left gives $\Phi^\top(\Phi\Phi^\top+\lambda I)\alpha=\Phi^\top y$. It suffices to solve $(K+\lambda I)\alpha=y$ for $K=\Phi\Phi^\top$. Strict convexity for positive penalty guarantees the resulting primal solution is unique. Prediction needs only similarities to training inputs.

## Worked matrix example

$$
\begin{bmatrix}1.5&0.5\\0.5&1.5\end{bmatrix}\alpha=\begin{bmatrix}1\\-1\end{bmatrix}\quad\Longrightarrow\quad\alpha=\begin{bmatrix}1\\-1\end{bmatrix}\tag{5}
$$

$$
\hat y_*=\begin{bmatrix}0.8&0.3\end{bmatrix}\begin{bmatrix}1\\-1\end{bmatrix}=0.5\tag{6}
$$

Here $K$ has unit diagonal and off-diagonal 0.5, with $\lambda=0.5$. The target points in a direction of eigenvalue 0.5. Multiplying back by $K$ gives training predictions $(0.5,-0.5)^\top$.

<details>
<summary>Check the arithmetic with scalar equations</summary>

For $K$ with diagonal 1 and off-diagonal $1/2$, $y=(1,-1)$ is an eigenvector with eigenvalue $1/2$. Taking $\lambda=1/2$ gives $\alpha=y$. At similarities $(.8,.3)$ the prediction is $.8-.3=.5$.

</details>

## Why a small kernel eigenvalue produces strong shrinkage

The training predictions are $\hat y=S_\lambda y$, where $S_\lambda=K(K+\lambda I)^{-1}$. For a symmetric positive semidefinite $K=U\operatorname{diag}(s_j)U^\top$, insert the eigendecomposition and cancel $U^\top U$.

$$
S_\lambda=U\operatorname{diag}\left(\frac{s_j}{s_j+\lambda}\right)U^\top.\tag{7}
$$

This is a smoothing matrix. Applying it twice generally shrinks the fit further, unlike an ordinary least-squares projection. Its trace is the sum of the shrinkage factors, often called the effective degrees of freedom for fixed kernel and penalty.

For the example, the eigenvectors point along $(1,1)$ and $(1,-1)$. Their eigenvalues are $3/2$ and $1/2$. At $\lambda=1/2$ the two factors are $3/4$ and $1/2$. Recombining the normalized eigenvectors gives

$$
S_\lambda=\tfrac18\begin{bmatrix}5&1\\1&5\end{bmatrix},\qquad
\operatorname{tr}(S_\lambda)=5/4.\tag{8}
$$

The same matrix can arise as a Gaussian process posterior mean operator if its noise variance equals $\lambda$ and its prior mean is zero. The regression objective alone does not supply a probability distribution for future outcomes.

### Trace one matrix entry

![Separate a shared signal from a contrast. Smoothing matrix (2 by 2) times Two targets (2 by 2) gives Fitted columns (2 by 2). Row 1, column 2 gives 1/2.](../diagrams/matrix/22_kernel_ridge.svg)

Column one keeps three quarters of a shared signal. Column two keeps one half of a contrast.

## Further analysis

**Can we leave out a point without solving the whole system again?**

Derive the leave-one-out residual from a single regularized Gram matrix. Assume a fixed kernel and a fixed positive diagonal penalty.

Move the omitted point first and write $K+\lambda I$ in blocks with scalar $a$, cross-column $b$ and remaining block $D$. Let $\alpha=(K+\lambda I)^{-1}y$. Eliminating the remaining coefficients gives

$$
(a-b^\top D^{-1}b)\alpha_1=y_1-b^\top D^{-1}y_{-1}.\tag{9}
$$

The right side is the deleted residual. Solving the same system with the first unit vector as response shows that the first inverse diagonal entry is $1/(a-b^\top D^{-1}b)$. Thus for any row $i$ the deleted residual equals $\alpha_i/[(K+\lambda I)^{-1}]_{ii}$. Relearning preprocessing within a fold can change the Gram matrix and invalidate the shortcut.

**Implementation problem.** Compute all deleted residuals with a single system solve. Check each one against an explicit fit on the remaining rows.

[Companion problem set](../notebooks/22_kernel_ridge.ipynb) · [Study note](../notes/22_kernel_ridge.md#problems)

**Connection to [Stacking (Stacked Generalization)](31_stacking.md).** What makes a deleted prediction suitable as a feature for a second model?

## Quick revision

**What to remember.** Kernel ridge solves a regularized system with one dual coefficient per training observation.

**Recall.** What happens to a target direction with eigenvalue zero?

<details>
<summary>Check your answer</summary>

Its fitted component is zero. The shrinkage factor is $s/(s+\lambda)$ for eigenvalue $s$. Solving for $\alpha$ is still well-defined because $\lambda>0$.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/22_kernel_ridge.ipynb)

## Notebook experiment

For two similar inputs, which is easier to retain, equal targets or opposite targets?

<details>
<summary>How to interpret the experiment</summary>

The common direction has eigenvalue 1.5 and the contrasting direction has eigenvalue 0.5. A function that gives similar inputs opposite values is penalized more strongly by this kernel.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn training centers and dual coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Check if increasing ridge strength reduces oscillations or pulls the entire curve too close to zero.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider regularized kernel expansions. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

A dense solve uses $O(n^3)$ time and $O(n^2)$ space. Use Cholesky for positive regularization and valid kernels. Most rows contribute at prediction. With a localized kernel, predictions far away approach zero unless a mean is supplied. Compare with SVR for sparsity.

## Check your understanding

1. Prove that this predictor equals the zero-mean Gaussian process posterior mean for a suitable noise variance.
2. Compare the same kernel with the Gaussian process lesson using matched noise and mean settings. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Set $\sigma^2=\lambda$ and use the same kernel and uncentered targets. Then $k_x^\top(K+\sigma^2 I)^{-1}y=k_x^\top\alpha$. Only the Gaussian process calculation here also supplies a posterior variance.

</details>

[Compare with Gaussian Processes](15_gaussian_processes.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

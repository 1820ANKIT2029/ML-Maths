# 03.4c · Kernel SVM (RBF, Polynomial, Sigmoid)

**Module 03** · Supervised Learning · Syllabus 4c · [Open the notebook](../notebooks/21_kernel_svm.ipynb)  
**Prerequisite** · [Support Vector Machines (SVM)](19_svm.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#solve-the-two-point-dual-exactly) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

A kernel SVM learns a maximum-margin decision in a feature space using similarities between pairs of inputs. Choose the kernel to express which differences should matter.

**How can an inner-product method separate curved clusters?**

![An inner cluster is surrounded by an outer ring in two dimensions. Plotting squared distance from the center puts the groups on opposite sides of a threshold.](../diagrams/21_kernel_svm.svg)

*The feature x₁² + x₂² makes a circular boundary possible with a single threshold. A kernel can supply a feature space without explicitly listing its coordinates.*

## Separate concentric groups by changing the features

Imagine a group of points near the origin surrounded by a ring of another class. A straight line leaves some of the ring on the wrong side. Adding $x_1^2+x_2^2$ turns the radius into a feature. A threshold on that feature draws a circle in the original plane.

A kernel computes an inner product $k(x,z)=\phi(x)^\top\phi(z)$ in a feature space. Training and prediction can use these values without constructing all the coordinates of $\phi$. For a fixed training set the table $K_{ij}=k(x_i,x_j)$ is the Gram matrix.

### Choose what similarity means

**Polynomial.** In one dimension $(1+xz)^2=1+2xz+x^2z^2$. Products of coordinates let a linear decision in feature space represent curved interactions in the input.

**Radial basis function.** The RBF kernel compares distance. With $\gamma=\log 2$, a point one unit away contributes similarity $1/2$ and one two units away contributes $1/16$. Large $\gamma$ gives a narrow region of influence.

**Sigmoid.** The function $\tanh(\gamma x^\top z+c)$ saturates as the inner product grows. Only some parameter and data combinations give a positive semidefinite Gram matrix. A negative eigenvalue beyond roundoff means the usual convex dual guarantee fails.

The dual derivation below introduces a multiplier $\alpha_i$ per training row. Only rows with nonzero multipliers contribute to the decision. Evaluating a new point requires similarities to those support vectors.

## Matrix form

For $n$ training rows define $K_{ij}=k(x_i,x_j)$, $D=\operatorname{diag}(y)$ with signed labels, and $Q=DKD$. For $q$ queries let $K_*$ have shape $q\times n$. Each multiplier $\alpha_i$ controls one training point's contribution.

$$
\max_{\alpha}\ \mathbf1_n^\top\alpha-\tfrac12\alpha^\top Q\alpha,\qquad 0\le\alpha_i\le C,\quad y^\top\alpha=0\tag{1}
$$

$$
f_*=K_*D\alpha+b\mathbf1_q,\qquad \hat y_*=\operatorname{sign}(f_*)\tag{2}
$$

Writing $w=\sum_i\alpha_i y_i\phi(x_i)$ eliminates the feature vector from the prediction. Each query needs only its kernel values against training rows, weighted by $y_i\alpha_i$.

### Derive the dual problem

For a soft margin in feature space, attach multipliers $\alpha_i\ge0$ to $1-\xi_i-y_if_i\le0$ and $\nu_i\ge0$ to $-\xi_i\le0$. Stationarity in $w,b,\xi_i$ gives $w=\sum_i\alpha_i y_i\phi_i$, $\sum_i\alpha_i y_i=0$ and $C-\alpha_i-\nu_i=0$.

The slack and intercept terms vanish by stationarity. The weight terms reduce to $\|w\|^2/2-w^\top\sum_i\alpha_i y_i\phi_i=-\|w\|^2/2$. As $w=b=0$ and every slack equal to 2 satisfy the inequalities strictly, strong duality applies to this convex program. We obtain $\sum_i\alpha_i-\frac12\sum_{ij}\alpha_i\alpha_j y_i y_j k_{ij}$ maximized with $0\le\alpha_i\le C$ and label balance.

A positive semidefinite Gram matrix keeps this concave. Polynomial $(\gamma x^\top z+c)^p$ with nonnegative parameters and positive integer degree includes interactions. Sigmoid $\tanh(\gamma x^\top z+c)$ can be indefinite.

$$
f(x)=\sum_i\alpha_i y_i k(x_i,x)+b,\quad k_{\rm RBF}=e^{-\gamma\|x-z\|^2}\tag{3}
$$

## Worked matrix example

$$
K=\begin{bmatrix}1&1/16\\1/16&1\end{bmatrix},\quad D=\begin{bmatrix}-1&0\\0&1\end{bmatrix},\quad\alpha=\begin{bmatrix}1\\1\end{bmatrix}\tag{4}
$$

$$
f_*=\begin{bmatrix}1/16&1\\1/2&1/2\end{bmatrix}\begin{bmatrix}-1\\1\end{bmatrix}=\begin{bmatrix}15/16\\0\end{bmatrix}\tag{5}
$$

For training inputs $-1,1$, the RBF kernel with $\gamma=\log 2$ gives $k(x,z)=2^{-(x-z)^2}$. With $C=1$ and $b=0$, the queries $1,0$ receive a positive score and a tie. Only rows with nonzero $\alpha_i$ are needed at prediction.

<details>
<summary>Check the arithmetic with scalar equations</summary>

With support points $-1,1$, labels $-1,1$, unit multipliers and zero intercept, use $\gamma=\log 2$. At query 1 the similarities are $1/16$ and 1. The illustrative score is $15/16$. At zero both similarities are $1/2$ so the score vanishes.

</details>

## Solve the two-point dual exactly

The worked matrix example uses equal multipliers. We can derive them. The labels are $(-1,1)$, so $y^\top\alpha=0$ implies $\alpha_1=\alpha_2=t$. With off-diagonal similarity $k=1/16$, multiplying by the label signs flips the off-diagonal entries of the Gram matrix.

$$
Q=\begin{bmatrix}1&-k\\-k&1\end{bmatrix},
\qquad
\alpha^\top Q\alpha=2(1-k)t^2.\tag{6}
$$

The dual reduces to maximizing $g(t)=2t-(1-k)t^2$ on $[0,C]$. The derivative is $2-2(1-k)t$, and the second derivative is negative for $k<1$. Hence

$$
t^*=\min\{C,1/(1-k)\}=\min\{C,16/15\}.\tag{7}
$$

With $C=1$ the upper bound is active. Symmetry permits $b=0$. Both training margins are $15/16$, so both points incur positive hinge loss despite correct predictions. If $C>16/15$, the multipliers are interior and both margins equal one.

**Kernel check.** For a valid feature map, $v^\top K v=\|\sum_i v_i\phi(x_i)\|^2\ge0$. This proves concavity after applying the label signs. To check the RBF directly for $\gamma\ge0$, factor out $e^{-\gamma\|x\|^2}e^{-\gamma\|z\|^2}$. The remaining exponential expands as $\sum_{p\ge0}(2\gamma)^p(x^\top z)^p/p!$. Each power is an inner product of degree-$p$ tensor powers, so every finite partial sum has a positive semidefinite Gram matrix. The quadratic forms remain nonnegative in the limit and after rescaling each feature vector by its factored exponential. The polynomial case follows from the same power argument with binomial coefficients.

A negative eigenvalue on a training Gram matrix rules out this inner-product representation for those inputs.

### Trace one matrix entry

![Evaluate the signed support-vector expansion. Query similarities (2 by 2) times Dα (2 by 1) gives Query scores (2 by 1). Row 1, column 1 gives 15/16.](../diagrams/matrix/21_kernel_svm.svg)

The first query has high similarity to the positive point. The second has equal similarity to both points and lands exactly on the boundary.

## Further analysis

**Is a symmetric similarity table always a valid kernel?**

Derive a necessary condition on every two-point Gram matrix. Decide whether self-similarity one and cross-similarity two can arise from inner products.

If $K_{ij}=\phi(x_i)^\top\phi(x_j)$, then any real coefficient vector $a$ satisfies

$$
a^\top Ka=\left\|\sum_i a_i\phi(x_i)\right\|^2\ge0.\tag{8}
$$

For two points this requires nonnegative diagonals and $K_{12}^2\le K_{11}K_{22}$ by Cauchy–Schwarz. With unit diagonal and cross-similarity two, $a=(1,-1)^\top$ gives $-2$. This would be a negative squared distance. A valid kernel guarantees positive semidefiniteness for every finite sample.

**Implementation problem.** Find a vector with a negative quadratic form. Compare the invalid table against a Gaussian kernel on the same two inputs.

[Companion problem set](../notebooks/21_kernel_svm.ipynb) · [Study note](../notes/21_kernel_svm.md#problems)

**Connection to [Kernel Ridge Regression](22_kernel_ridge.md).** Does adding a positive diagonal automatically repair every invalid similarity matrix? How large must the shift be for this example?

## Quick revision

**What to remember.** A kernel changes the geometry of a margin classifier through pairwise similarities.

**Recall.** Why does a positive semidefinite Gram matrix matter?

<details>
<summary>Check your answer</summary>

For every $v$, $v^\top Qv=(Dv)^\top K(Dv)\ge0$, so the dual is concave. RBF and standard polynomial kernels satisfy this condition. A sigmoid kernel can fail it.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/21_kernel_svm.ipynb)

## Notebook experiment

Keep the support points and weights fixed. How does gamma change the range of influence of each support point?

<details>
<summary>How to interpret the experiment</summary>

The boundary remains at zero by symmetry, but each peak narrows as gamma grows. This isolates the kernel shape. Refitting an SVM can also change which examples are support vectors and how much weight they receive.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn support vectors and dual coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Compare the boundary shapes. A sigmoid fit can be unreliable even when the solver returns a model.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider maximum-margin decisions in kernel feature space. Use hinge loss $\max(0,1-yf(x))$. Convert the binary labels to $\{-1,1\}$ for this derivation. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

A full Gram matrix needs $O(n^2d)$ time to build and $O(n^2)$ storage. Solver cost can be much higher. Inspect small-sample eigenvalues for indefinite kernels. Tune scale and C jointly if the boundary forms tiny islands.

## Check your understanding

1. Expand the degree-two polynomial kernel for scalar inputs and identify its three explicit features for unit scale and offset.
2. Compute the smallest eigenvalue of each candidate Gram matrix on 30 training rows. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Expand $(1+xz)^2=1+2xz+x^2z^2$. The corresponding feature vector is $(1,\sqrt2 x,x^2)$, whose dot product recovers all three terms.

</details>

[Compare with Kernel Ridge Regression](22_kernel_ridge.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)

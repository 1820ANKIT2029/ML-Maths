# 12.17a–e · Regularization and Implicit Bias

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/49_regularization.md) · [Lecture](../lectures/49_regularization.md) · [Notebook](../notebooks/49_regularization.ipynb)

**Syllabus coverage.** Regularization (Penalty-based, Architecture-based, Data-based, Training-based, Bayesian & Implicit)

## 1. Why deliberately accept a worse training fit?

When columns are nearly redundant, large opposite coefficients can cancel on training examples. A penalty makes such solutions costly and can reduce the sensitivity of the fitted model to small changes in the data.

![Regularization and Implicit Bias · For squared singular values 0.25 and 4, the same ridge penalty shrinks the weak direction more strongly.](../diagrams/49_regularization.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X,y$ | centered n by d design and centered target n-vector |
| $w$ | d-vector of coefficients |
| $\lambda$ | positive ridge penalty on the sum-of-squares scale |
| $I_d$ | d by d identity matrix |
| $J$ | penalized objective |

$$
J(w)=\tfrac12\|Xw-y\|_2^2+\tfrac\lambda2 w^\top w,\qquad \nabla J=X^\top(Xw-y)+\lambda w\tag{1}
$$

Set the gradient to zero and collect terms in w. For every nonzero vector z the curvature is $\|Xz\|^2+\lambda\|z\|^2>0$. Thus the system has a unique solution even if X is rank deficient.

$$
(X^\top X+\lambda I_d)\hat w=X^\top y,\qquad \hat w=(X^\top X+\lambda I_d)^{-1}X^\top y\tag{2}
$$

Solve the linear system numerically. The inverse expresses the analytic result. Recover an unpenalized intercept from training means. Changing half the sum to half the mean requires dividing the penalty coefficient by $n$.

## 3. A worked example

Multiply **Ridge inverse in eigenbasis** by **Rotated target products**. Predict the shape of **Ridge coefficients** and compute its top-left entry.

![Ridge inverse in eigenbasis times Rotated target products gives Ridge coefficients](../diagrams/matrix/49_regularization.svg)

$$
\begin{bmatrix}1/2&0\\0&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\end{bmatrix}=\begin{bmatrix}1\\4/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (0)(4)=1$. For eigenvalues one and four and penalty one, the unpenalized coefficients would be two and one. Ridge gives one and 0.8. The less stable direction shrinks more.

### How does the singular value decomposition reveal shrinkage?

Let the compact decomposition be $X=U\Sigma V^\top$ with orthonormal columns and positive singular values $s_j$. Diagonalizing the Gram matrix separates the coordinates.

$$
\hat w=V\operatorname{diag}\!\left(\frac{s_j}{s_j^2+\lambda}\right)U^\top y,\qquad \frac{\hat w_j^{\rm rotated}}{\hat w_{j,\rm LS}^{\rm rotated}}=\frac{s_j^2}{s_j^2+\lambda}\tag{4}
$$

The ratio is for nonzero least-squares coordinates. Tiny singular values produce large least-squares amplification that ridge suppresses.

## 4. Why exclude the intercept from the penalty?

Changing the target origin should shift the fitted baseline without changing slopes. Centering removes the intercept from the penalized problem.

### When does a Gaussian prior reproduce ridge?

Independent Gaussian errors with variance $\sigma^2$ and a zero-mean isotropic Gaussian coefficient prior with variance $\tau^2$ give a posterior mode with $\lambda=\sigma^2/\tau^2$ under the sum convention.

### Compare the same penalty across conventions

The negative log posterior, up to constants, is $\|y-Xw\|^2/(2\sigma^2)+\|w\|^2/(2\tau^2)$. Multiplying by $\sigma^2$ gives the sum convention. Dividing that objective by $n$ gives a half-mean data loss with penalty coefficient $\lambda/n$ multiplying $\|w\|^2/2$. For plain MSE and the same penalty form, multiply that entire half-mean objective by two. The coefficient becomes $2\lambda/n$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Penalty strength | shrinkage toward zero | sensitivity to noise | underfitting |

**Strength.** Positive ridge improves conditioning and controls coefficient growth.

**Assumptions and limitations.** Ridge depends on feature scale and rarely produces exact zeros.

**Time and space.** For a dense Gram solve, training takes $O(nd^2+d^3)$ time and $O(d^2)$ extra space. Prediction uses $O(d)$ time per row.

| Method or check | How to use it |
|---|---|
| **Penalty-based** | Use L2 for shrinkage, L1 for sparsity or elastic net for both. |
| **Architecture-based** | Restrict widths, share weights or impose known symmetries. |
| **Data-based** | Augment with label-preserving transformations chosen for the domain. |
| **Training-based** | Use early stopping or dropout and monitor validation performance. |
| **Bayesian** | Use explicit prior assumptions and examine posterior uncertainty. |
| **Implicit** | For consistent linear least squares, gradient descent from zero with a suitable step converges to the minimum-norm interpolant. |

## 6. Experiment

Compare a direct ridge solve to its singular-value expression, then choose strength using fold-local scaling.

<details>
<summary>Worked solution</summary>

The two coefficient vectors must agree. Confirm the norm cannot increase with the penalty on a fixed design.

</details>

## 7. Problem set

1. Why exclude the intercept from the penalty?
2. When does a Gaussian prior reproduce ridge?
3. Compare a direct ridge solve to its singular-value expression, then choose strength using fold-local scaling.

[Open the problem set](../notebooks/49_regularization.ipynb) · [Scaling and Normalization](../notes/08_scaling.md) · [Embedded Feature Selection](../notes/24_embedded_selection.md) · [Bias, Variance and Modern Learning Curves](../notes/46_bias_variance.md)

Further reading · [Regularization](https://www.deeplearningbook.org/contents/regularization.html) · [Linear](https://scikit-learn.org/stable/modules/linear_model.html) · [CS229](https://github.com/maxim5/cs229-2018-autumn)

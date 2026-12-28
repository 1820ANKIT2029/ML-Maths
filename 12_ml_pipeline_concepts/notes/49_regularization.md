# 12.17a–e · Regularization and Implicit Bias

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/49_regularization.md) · [Lecture](../lectures/49_regularization.md) · [Notebook](../notebooks/49_regularization.ipynb)

### 1. The Big Picture (What & Why)

**Why deliberately accept a worse training fit?**

When columns are nearly redundant, large opposite coefficients can cancel on training examples. A penalty makes such solutions costly and can reduce the sensitivity of the fitted model to small changes in the data.

### 2. How It Works (Intuition & Algorithm)

~~~text
Center and scale with training statistics
      |
      v
Add a complexity penalty and solve for the new coefficients
      |
      v
Choose strength by validation and refit on development data
~~~

| Method or check | How to use it |
|---|---|
| **Penalty-based** | Use L2 for shrinkage, L1 for sparsity or elastic net for both. |
| **Architecture-based** | Restrict widths, share weights or impose known symmetries. |
| **Data-based** | Augment with label-preserving transformations chosen for the domain. |
| **Training-based** | Use early stopping or dropout and monitor validation performance. |
| **Bayesian** | Use explicit prior assumptions and examine posterior uncertainty. |
| **Implicit** | For consistent linear least squares, gradient descent from zero with a suitable step converges to the minimum-norm interpolant. |

### 3. Visual / Diagram

![Regularization and Implicit Bias · For squared singular values 0.25 and 4, the same ridge penalty shrinks the weak direction more strongly.](../diagrams/49_regularization.svg)

For squared singular values 0.25 and 4, the same ridge penalty shrinks the weak direction more strongly.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Ridge inverse in eigenbasis** by **Rotated target products**. Predict the shape of **Ridge coefficients** and compute its top-left entry.

![Ridge inverse in eigenbasis times Rotated target products gives Ridge coefficients](../diagrams/matrix/49_regularization.svg)

$$
\begin{bmatrix}1/2&0\\0&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\end{bmatrix}=\begin{bmatrix}1\\4/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (0)(4)=1$. For eigenvalues one and four and penalty one, the unpenalized coefficients would be two and one. Ridge gives one and 0.8. The less stable direction shrinks more.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Penalty strength | shrinkage toward zero | sensitivity to noise | underfitting |

**Strength.** Positive ridge improves conditioning and controls coefficient growth.

**Assumptions and limitations.** Ridge depends on feature scale and rarely produces exact zeros.

**Time and space.** For a dense Gram solve, training takes $O(nd^2+d^3)$ time and $O(d^2)$ extra space. Prediction uses $O(d)$ time per row.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare a direct ridge solve to its singular-value expression, then choose strength using fold-local scaling.

**Sanity check.** The two coefficient vectors must agree. Confirm the norm cannot increase with the penalty on a fixed design.

[Open the problem set](../notebooks/49_regularization.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why exclude the intercept from the penalty?**

<details>
<summary>Worked solution</summary>

Changing the target origin should shift the fitted baseline without changing slopes. Centering removes the intercept from the penalized problem.

</details>

**Related topics.** [Scaling and Normalization](../notes/08_scaling.md) · [Embedded Feature Selection](../notes/24_embedded_selection.md) · [Bias, Variance and Modern Learning Curves](../notes/46_bias_variance.md)

Further reading · [Regularization](https://www.deeplearningbook.org/contents/regularization.html) · [Linear](https://scikit-learn.org/stable/modules/linear_model.html) · [CS229](https://github.com/maxim5/cs229-2018-autumn)

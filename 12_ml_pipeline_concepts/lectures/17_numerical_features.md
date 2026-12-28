# 12.7a · Numerical Feature Engineering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/17_numerical_features.md) · [Lecture](../lectures/17_numerical_features.md) · [Notebook](../notebooks/17_numerical_features.ipynb)

**Syllabus coverage.** Numerical Transformations (10)

## 1. How can a straight-line model learn a curved response?

Transform the input before fitting. A quadratic captures a turning point and a product allows one feature to change another's effect. The coefficients remain linear in the expanded design.

![Numerical Feature Engineering · Adding the square of the input to one plus x creates a curved prediction with a turning point.](../diagrams/17_numerical_features.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x,z$ | numeric inputs |
| $\phi$ | basis column |
| $\Phi$ | stacked basis rows |
| $w$ | coefficients |
| $y$ | training labels |
| $\lambda$ | ridge penalty |

$$
\phi(x,z)=[1,x,z,xz,x^2]^\top,\qquad \hat y=\Phi w\tag{1}
$$

The derivative with respect to x is $w_2+w_4z+2w_5x$ with one-based indexing. To fit, minimize squared residuals plus $\lambda w^\top Dw$, where D leaves the intercept unpenalized. Equating the gradient to zero gives

$$
(\Phi^\top\Phi+\lambda D)w=\Phi^\top y\tag{2}
$$

Use stable solves and fit scale parameters inside each fold. Check denominators and transformation domains explicitly before expanding.

## 3. A worked example

Multiply **Polynomial design** by **Weights**. Predict the shape of **Predictions** and compute its top-left entry.

![Polynomial design times Weights gives Predictions](../diagrams/matrix/17_numerical_features.svg)

$$
\begin{bmatrix}1&-1&1\\1&0&0\\1&2&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}1\\1\\7\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (-1)(1) + (1)(1)=1$. For inputs minus one, zero and two, the outputs are one, one and seven.

### How many quadratic columns are there?

Count an intercept, d original features, d squares and unordered distinct pairs.

$$
1+2d+d(d-1)/2=(d+1)(d+2)/2\tag{4}
$$

For ten inputs this gives 66 columns.

## 4. Is a polynomial model linear?

It is linear in the fitted coefficients and generally nonlinear in the raw inputs.

### Why center before forming powers?

It can reduce collinearity and makes lower-order effects refer to a meaningful reference value.

### When does the fit identify every coefficient?

For $D$ symmetric positive semidefinite and $\lambda\ge0$, the gradient is $2\Phi^\top(\Phi w-y)+2\lambda Dw$. At $\lambda>0$ the quadratic form of the normal matrix is $\|\Phi v\|^2+\lambda v^\top Dv$. It vanishes precisely on $\ker\Phi\cap\ker D$. Uniqueness therefore requires this intersection to contain only zero. If only the intercept is unpenalized and there is at least one row, the nonzero constant column satisfies this requirement.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Degree | basis complexity | missed curvature | unstable extrapolation |

**Strength.** Adds interpretable interactions.

**Assumptions and limitations.** High powers magnify large values.

**Time and space.** A full quadratic design has $O(d^2)$ columns and $O(nd^2)$ construction cost and storage.

| Method or check | How to use it |
|---|---|
| **Square** | Represent a turning point. |
| **Higher powers** | Permit additional bends. |
| **Interaction** | Multiply inputs whose effects vary jointly. |
| **Ratio** | Guard small denominators. |
| **Difference** | Express deviation from a reference. |
| **Absolute value** | Model symmetric magnitude. |
| **Logarithm** | Represent proportional change. |
| **Root** | Compress nonnegative measurements. |
| **Binning** | Represent thresholds using intervals. |
| **Splines** | Join local polynomials at knots. |

## 6. Experiment

Compare degrees on the same folds for a noisy quadratic response.

<details>
<summary>Worked solution</summary>

Degree two should capture curvature. Higher degree need not improve validation.

</details>

## 7. Problem set

1. Is a polynomial model linear?
2. Why center before forming powers?
3. Compare degrees on the same folds for a noisy quadratic response.

[Open the problem set](../notebooks/17_numerical_features.ipynb) · [Scaling and Normalization](../notes/08_scaling.md) · [Embedded Feature Selection](../notes/24_embedded_selection.md)

Further reading · [Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) · [Linear](https://scikit-learn.org/stable/modules/linear_model.html)

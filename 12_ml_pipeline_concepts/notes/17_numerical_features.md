# 12.7a · Numerical Feature Engineering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/17_numerical_features.md) · [Lecture](../lectures/17_numerical_features.md) · [Notebook](../notebooks/17_numerical_features.ipynb)

### 1. The Big Picture (What & Why)

**How can a straight-line model learn a curved response?**

Transform the input before fitting. A quadratic captures a turning point and a product allows one feature to change another's effect. The coefficients remain linear in the expanded design.

### 2. How It Works (Intuition & Algorithm)

~~~text
Identify plausible nonlinear relationships
      |
      v
Construct a basis inside the fitted pipeline
      |
      v
Regularize and compare validation error
~~~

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

### 3. Visual / Diagram

![Numerical Feature Engineering · Adding the square of the input to one plus x creates a curved prediction with a turning point.](../diagrams/17_numerical_features.svg)

Adding the square of the input to one plus x creates a curved prediction with a turning point.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Polynomial design** by **Weights**. Predict the shape of **Predictions** and compute its top-left entry.

![Polynomial design times Weights gives Predictions](../diagrams/matrix/17_numerical_features.svg)

$$
\begin{bmatrix}1&-1&1\\1&0&0\\1&2&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}1\\1\\7\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (-1)(1) + (1)(1)=1$. For inputs minus one, zero and two, the outputs are one, one and seven.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Degree | basis complexity | missed curvature | unstable extrapolation |

**Strength.** Adds interpretable interactions.

**Assumptions and limitations.** High powers magnify large values.

**Time and space.** A full quadratic design has $O(d^2)$ columns and $O(nd^2)$ construction cost and storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare degrees on the same folds for a noisy quadratic response.

**Sanity check.** Degree two should capture curvature. Higher degree need not improve validation.

[Open the problem set](../notebooks/17_numerical_features.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is a polynomial model linear?**

<details>
<summary>Worked solution</summary>

It is linear in the fitted coefficients and generally nonlinear in the raw inputs.

</details>

**Related topics.** [Scaling and Normalization](../notes/08_scaling.md) · [Embedded Feature Selection](../notes/24_embedded_selection.md)

Further reading · [Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) · [Linear](https://scikit-learn.org/stable/modules/linear_model.html)

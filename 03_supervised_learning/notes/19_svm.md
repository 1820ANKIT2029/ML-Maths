# 03.4a · Support Vector Machines (SVM)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/19_svm.md) · [Worked matrix example](../lectures/19_svm.md#worked-matrix-example) · [Colab notebook](../notebooks/19_svm.ipynb)

### 1. The Big Picture (What & Why)

**Which examples determine the width of a linear separator?**

- **What is it?** A support vector machine looks for a boundary with a wide gap between classes. It allows some points into the gap when a perfect separation would be too costly.
- **Why do we use it?** Several lines may separate the same data. The margin principle favors a boundary with more room on both sides.
- **Real-World Analogy:** Place a roadway between two groups of buildings and make the clear strip as wide as possible.
- **Best Used For:** Binary classification with many scaled or sparse features, such as document tags.

### 2. How It Works (Intuition & Algorithm)

1. Map labels to opposite signs and compute signed scores.
2. Balance a small weight norm against penalties for scores below the unit margin.
3. Optimize the convex objective and classify new rows by the sign.

### 3. Visual / Diagram

```text
negative       margin   boundary   margin       positive
  -   -          |         |         |          +   +
                -1         0        +1       score
```

![For a separator at x = 0, the nearest points at −1 and 1 set the boundaries of the margin. The outer points at −2 and 2 lie beyond it.](../diagrams/19_svm.svg)

*At slope 1 and intercept 0, the signed scores of the two inner points are exactly one. The distance between the two dashed lines is 2.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. There are $n$ observations. A signed margin of one marks the edge of the margin region.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ y$ | $n\times d,\ n\times1$ | Rows $x_i^\top$ with $d$ features and signed class labels $y_i\in\{-1,1\}$. |
| $w,\ b$ | $d\times1,\ 1$ | Vector perpendicular to the separating plane and its offset. |
| $f,\ m,\ D$ | $n\times1,\ n\times1,\ n\times n$ | Raw scores, signed margins $m_i=y_i f_i$ and the diagonal label matrix $D=\operatorname{diag}(y)$. |
| $C,\ \eta$ | $1$ | Cost of a hinge violation and step size for the illustrated primal update. |
| $[u]_+,\ \mathbf1_n$ | $1,\ n\times1$ | Positive part $\max(0,u)$, applied entrywise to vectors, and a column of ones. |

**Model / Hypothesis Equation (Normal Form):** $f(x)=w^\top x+b$ where $w$ is normal to the boundary and $b$ shifts it.

**Loss / Objective Function:** The squared norm favors a wide strip of width $2/\|w\|$. $C>0$ weights hinge violations. A point with margin 0.7 pays $0.3C$ despite having the right sign.

**How the equations follow**

The decision is the sign of $f(x)$, with a fixed rule for zero. The boundary is $w^\top x+b=0$. Moving by distance $t$ along $w/\|w\|$ changes the score by $t\|w\|$. The two planes at scores $-1$ and $1$ are therefore $2/\|w\|$ apart.

$$
\xi_i\ge0,\quad m_i\ge1-\xi_i\quad\Longrightarrow\quad \xi_i^{\min}=\max(0,1-m_i).\tag{1}
$$

The slack $\xi_i$ measures the shortfall below the desired signed score. Positive margins below one classify correctly but still pay a penalty. Minimizing the weight norm enlarges the gap, while minimizing total slack discourages violations.

**Matrix form**

$$
f=Xw+b\mathbf1_n,\qquad m=Df,\qquad \hat y=\operatorname{sign}(f)\tag{2}
$$

$$
\min_{w,b}\ \tfrac12w^\top w+C\mathbf1_n^\top[\mathbf1_n-m]_+\tag{3}
$$

**Optimization / Update Rule:** For violated indices $V=\{i:m_i<1\}$ take $w\leftarrow w-\eta(w-C\sum_{i\in V}y_ix_i)$ and $b\leftarrow b+\eta C\sum_{i\in V}y_i$ with step $\eta$. LinearSVC uses a dual solver and also penalizes its synthetic intercept feature.

**Worked example**

$$
X=\begin{bmatrix}-2\\-1\\1\\2\end{bmatrix},\quad y=\begin{bmatrix}-1\\-1\\1\\1\end{bmatrix},\quad w=0.5,\quad b=0\tag{4}
$$

$$
m=\begin{bmatrix}1\\0.5\\0.5\\1\end{bmatrix},\quad[\mathbf1_4-m]_+=\begin{bmatrix}0\\0.5\\0.5\\0\end{bmatrix}\tag{5}
$$

All labels are correct. At $C=1$ the objective is $0.125+1=1.125$. At $w=1$, all four hinge losses vanish and the objective falls to $0.5$. The two inner rows touch the margin planes and the gap is $2/\|w\|=2$.

**Trace one matrix entry**

![Recover the slope from two support vectors. Xᵀ (1 by 4) times Signed weights (4 by 1) gives Slope w (1 by 1). Row 1, column 1 gives 1.](../diagrams/matrix/19_svm.svg)

For support multipliers $\alpha_i$, the fitted slope is $w=\sum_i\alpha_i y_i x_i$. Both inner points have $\alpha_i=1/2$ and contribute $1/2$. The outer points have zero multipliers, so neither contributes to this slope.

**Key Assumptions:** A linear separator with relatively few violations is plausible and feature scales represent meaningful distances.

#### Further analysis

**How does a soft margin become a hard margin?**

Use points $(-1,-1)$ and $(1,1)$ where each pair gives input and class label. Derive the optimal slope as a function of the sum-loss penalty C. Determine when zero hinge loss is attained.

<details>
<summary>Worked argument</summary>

The summed hinge loss is convex and even in the intercept for fixed slope $w$, so zero is an optimal intercept. At that value both signed scores equal $w$. The objective becomes

$$
J(w)=w^2/2+2C\max(0,1-w),\qquad w^*=\min(2C,1).\tag{6}
$$

Below one the derivative is $w-2C$. Above one the penalty vanishes and the quadratic increases. Thus the solution reaches the hard-margin slope at $C=1/2$. Further increasing $C$ changes neither the slope nor the predictions. This threshold uses a sum of losses. Averaging the losses changes the scale of $C$.

</details>

[Full lecture and related problem](../lectures/19_svm.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| C | Violation cost | Underfits | Sensitive to outliers |
| tol | Solver tolerance | Long optimization | Imprecise margin |

**Strengths (Pros):**

- Convex fitting
- Fast linear prediction

**Weaknesses (Cons):**

- Linear boundary
- Scores need calibration for probabilities

**Time & Space Complexity:** A primal pass takes $O(nd)$ time and $O(d)$ working space. A dual solver also stores $O(n)$ multipliers. Score a row in $O(d)$ time with $O(d)$ coefficients.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Inspect the signed margin histogram after mapping both labels to signs. Check validation accuracy for several C values.

**Before the experiment.** If we keep the intercept at zero, how does the preferred slope respond to a cheaper violation penalty?

**Practice:** [Open the Colab notebook](../notebooks/19_svm.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Correct classification means positive margin. Zero hinge loss requires margin at least one.
- **Related Topics:** [Logistic Regression](05_logistic_regression.md) · [Kernel SVM (RBF, Polynomial, Sigmoid)](21_kernel_svm.md) · [Perceptron](40_perceptron.md)

#### Problems

1. Why does doubling every coefficient leave the decisions unchanged but change the objective?
2. Use points $(-1,-1)$ and $(1,1)$ where each pair gives input and class label. Derive the optimal slope as a function of the sum-loss penalty C. Determine when zero hinge loss is attained.
3. Minimize the one-dimensional objective over a grid for three values of C. Check both the slope and the resulting margin.

<details>
<summary>Check your reasoning</summary>

The signs of the scores stay fixed. The norm penalty grows fourfold and the signed scores double, which can move points into or out of the zero-loss region.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/19_svm.ipynb)

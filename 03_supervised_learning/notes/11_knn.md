# 03.2a · K-Nearest Neighbors (KNN)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/11_knn.md) · [Worked matrix example](../lectures/11_knn.md#worked-matrix-example) · [Colab notebook](../notebooks/11_knn.ipynb)

### 1. The Big Picture (What & Why)

**When can a local vote beat a global boundary?**

- **What is it?** K-nearest neighbors finds the closest training examples to a new case. It predicts by voting on their labels or averaging their numeric outcomes.
- **Why do we use it?** One global boundary can miss small clusters. Nearby labeled examples let the boundary adapt to the data.
- **Real-World Analogy:** Estimate a home's price using the closest comparable properties.
- **Best Used For:** Low-dimensional numeric data with meaningful distances, for classification or regression.

### 2. How It Works (Intuition & Algorithm)

1. Scale the training coordinates and store the labeled rows.
2. Compute distances from a new query and retain the closest k rows.
3. Average their responses or vote using their class fractions.

### 3. Visual / Diagram

```text
query -> nearest labels [A, B, A]
         votes A = 2, B = 1 -> predict A
```

![At 2.2 the closest point is class 1 at 2. Among the closest three points, the two at 3 and 4 give class 0 the majority.](../diagrams/11_knn.svg)

*The point at 4 is closer than the one at 0. Adding the second and third neighbors changes the prediction from class 1 to class 0.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. The training set has $n$ rows. We predict $q$ new cases, each with $d$ features.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ Q$ | $n\times d,\ q\times d$ | Training inputs and queries, each with $d$ coordinates. |
| $D,\ A$ | $q\times n$ | Query-to-training distances and normalized neighbor weights. $A_{ij}$ weights training row $j$ for query $i$. |
| $k,\ N_k(x)$ | $1,\ \text{set of }k\text{ indices}$ | Number of neighbors and the indices of those closest to $x$. |
| $Y,\ y$ | $n\times K,\ n\times1$ | One-hot labels ($Y_{jc}=1$ for the observed class only) or numeric regression targets. |
| $\hat P,\ \hat c$ | $q\times K,\ q\times1$ | Estimated class fractions and winning class indices. $\mathbf1[\cdot]$ equals one for a true condition. |

**Model / Hypothesis Equation (Normal Form):** $\hat p_c(x)=k^{-1}\sum_{j\in N_k(x)}\mathbf1[y_j=c]$ for the neighbor set $N_k(x)$ and candidate class $c$.

**Loss / Objective Function:** There is no global parameter fit. The local mean minimizes $\sum_{j\in N_k(x)}(y_j-t)^2$ over constants $t$. Majority vote minimizes the local count of wrong labels.

**How the equations follow**

Compute $D_{ij}=\sqrt{\sum_{a=1}^d(Q_{ia}-X_{ja})^2}$. Give each of the $k$ smallest distances per row weight $1/k$ and all others zero. Break ties consistently. The row sums are one.

$$
\hat P_{ic}=\sum_{j=1}^n A_{ij}Y_{jc},\qquad\hat y_i=\sum_{j=1}^n A_{ij}y_j.\tag{1}
$$

For class $c$ the sum counts matching neighbors and divides by $k$. For regression, differentiating the local squared loss gives $2kt-2\sum_{j\in N_k(x)}y_j=0$, so the minimizing constant $t$ is the neighbor average.

**Matrix form**

$$
\hat P=AY,\qquad \hat c_i=\arg\max_c\hat P_{ic},\qquad \hat y_{\rm reg}=Ay\tag{2}
$$

For any query, its row of $A$ sums to one. Multiplication by the class column $Y_{:c}$ returns the fraction of selected neighbors labeled $c$. Break distance ties consistently.

**Optimization / Update Rule:** Store the data. At query time select the smallest distances and multiply by the label matrix as above.

**Worked example**

$$
D=\begin{bmatrix}2.2&0.2&0.8&1.8\end{bmatrix},\quad A=\tfrac13\begin{bmatrix}0&1&1&1\end{bmatrix}\tag{3}
$$

$$
AY=\tfrac13\begin{bmatrix}0&1&1&1\end{bmatrix}\begin{bmatrix}1&0\\0&1\\1&0\\1&0\end{bmatrix}=\begin{bmatrix}2/3&1/3\end{bmatrix}\tag{4}
$$

At query 2.2, the three closest rows vote for classes 1, 0 and 0. Class 0 wins. With $k=1$ the second row alone determines the prediction, so it flips to 1.

**Trace one matrix entry**

![A single row of the neighborhood matrix. Selected rows (1 by 4) times One-hot labels (4 by 2) gives Class counts (1 by 2). Row 1, column 1 gives 2.](../diagrams/matrix/11_knn.svg)

The selected rows contribute two votes to class 0. Divide both counts by three to get class probabilities.

**Key Assumptions:** Nearby points should have similar responses. Irrelevant dimensions and incompatible units weaken this assumption.

#### Further analysis

**Why can more neighbors give a worse prediction?**

Assume independent errors with variance one. At a query with true mean zero, the nearest three means are 0, 0 and 3. Compare the expected squared errors of averaging two and three responses.

<details>
<summary>Worked argument</summary>

Condition on the locations. Write $m_j$ for the mean at neighbor $j$ and $m_*$ for the query mean. The average of $k$ independent errors of variance $\sigma^2$ has variance $\sigma^2/k$. Squaring the error and taking expectation removes the cross term.

$$
E[(\hat m_k-m_*)^2]=\left(k^{-1}\sum_{j=1}^k m_j-m_*\right)^2+\sigma^2/k.\tag{5}
$$

The two-neighbor estimate has risk $1/2$. The third point introduces bias one, increasing the risk to $4/3$. A fresh noisy target adds the same independent noise variance to both risks.

</details>

[Full lecture and related problem](../lectures/11_knn.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| n_neighbors | Neighborhood size | Memorizes noise | Blurs local structure |
| Minkowski p | Distance exponent | Many small differences dominate near 1 | Largest difference dominates |

**Strengths (Pros):**

- No iterative training
- Flexible local decisions

**Weaknesses (Cons):**

- Slow large-scale queries
- Distances degrade in high dimensions

**Time & Space Complexity:** Brute-force storage and setup take $O(nd)$ space and time. Query time is $O(nd+n\log n)$ with a full sort and $O(n)$ temporary space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot validation accuracy versus k. Compare training accuracy at one neighbor with the held-out result.

**Before the experiment.** Can the closest point outweigh two others? Compare equal voting and inverse distance voting at 2.2.

**Practice:** [Open the Colab notebook](../notebooks/11_knn.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Scaling before splitting lets held-out feature values influence which training rows appear nearest.
- **Related Topics:** [Radius Neighbors](12_radius_neighbors.md) · [Kernel SVM (RBF, Polynomial, Sigmoid)](21_kernel_svm.md) · [Radial Basis Function Networks (RBF)](42_rbf_network.md)

#### Problems

1. Why standardize features before computing distances?
2. Assume independent errors with variance one. At a query with true mean zero, the nearest three means are 0, 0 and 3. Compare the expected squared errors of averaging two and three responses.
3. Enumerate all eight possible independent sign errors. Check the exact risk of each average against its bias and variance.

<details>
<summary>Check your reasoning</summary>

A feature measured in large units can dominate the distance sum. Fit the scale on training rows and reuse it on every query.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/11_knn.ipynb)

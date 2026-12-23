# 03.2b · Radius Neighbors

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/12_radius_neighbors.md) · [Worked matrix example](../lectures/12_radius_neighbors.md#worked-matrix-example) · [Colab notebook](../notebooks/12_radius_neighbors.ipynb)

### 1. The Big Picture (What & Why)

**What should a classifier do if the nearest example is still very far away?**

- **What is it?** Radius neighbors uses every training example within a chosen distance of a new case. Some cases have many neighbors and some have none.
- **Why do we use it?** A fixed neighbor count always reaches for evidence, even far away. A radius makes unsupported predictions visible.
- **Real-World Analogy:** Ask everyone within a ten-minute walk for advice and record when nobody is nearby.
- **Best Used For:** Low-dimensional spatial or sensor data with a meaningful distance limit and an explicit fallback.

### 2. How It Works (Intuition & Algorithm)

1. Scale inputs and choose a radius on validation data.
2. Collect all training rows within the cutoff for each query.
3. Normalize votes where possible. Flag empty neighborhoods before using a fallback.

### 3. Visual / Diagram

```text
distance: 0 ---- A ---- B --- A --- | ---- B
                                  radius
inside: A, B, A -> vote A    empty set -> fallback
```

![A radius of 0.5 selects one row at query 2.2 but no rows at query 6.](../diagrams/12_radius_neighbors.svg)

*The lower query has no local vote. A majority fallback still returns a label, so track coverage alongside accuracy.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. The distance between two points is measured over $d$ feature coordinates. A radius includes points exactly on its boundary.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $D,\ M$ | $q\times n$ | Distances and inclusion indicators for $q$ queries and $n$ training rows. |
| $r,\ N_r(x)$ | $1,\ \text{index set}$ | Maximum allowed distance and the training indices inside that radius. |
| $Y,\ C$ | $n\times K,\ q\times K$ | One-hot training labels and vote totals for each of $K$ classes. |
| $s,\ \hat P$ | $q\times1,\ q\times K$ | Neighbor counts and class fractions, defined for covered rows. $\mathbf1_n$ is a column of ones. |

**Model / Hypothesis Equation (Normal Form):** $\hat p_c(x)=\sum_{j\in N_r(x)}\mathbf1[y_j=c]/|N_r(x)|$ when the neighborhood contains at least one row. The denominator counts rows within $r$.

**Loss / Objective Function:** A majority vote minimizes misclassified neighbors within the ball. Select the cutoff by balancing validation error against the fraction of uncovered queries.

**How the equations follow**

For query $i$ and training row $j$, set $M_{ij}=\mathbf1[D_{ij}\le r]$. Each entry is one if the point is close enough and zero otherwise. Summing the mask gives $s=M\mathbf1_n$.

$$
C_{ic}=\sum_{j=1}^n M_{ij}Y_{jc},\qquad s_i=\sum_{c=1}^K C_{ic}.\tag{1}
$$

A prediction of class $c$ makes $s_i-C_{ic}$ local mistakes. The largest vote minimizes that number. At $s_i=0$ every class has zero votes, so normalization is undefined. Coverage measures how often the data actually support a decision.

**Matrix form**

$$
C=MY,\qquad \hat P_{i:}=C_{i:}/s_i\quad(s_i>0)\tag{2}
$$

$$
\mathrm{coverage}=\tfrac1q\sum_i\mathbf1[s_i>0]\tag{3}
$$

Each entry of $C$ counts neighbors of a particular class. If a row of $M$ is all zero, division cannot create a probability. Record that row as uncovered before applying a fallback.

**Optimization / Update Rule:** Store $n$ rows of dimension $d$. Threshold distances, count labels and divide only where $s_i>0$. The notebook’s quick fit defaults to the most frequent training class otherwise.

**Worked example**

$$
D=\begin{bmatrix}2.2&0.2&0.8&1.8\\6&4&3&2\end{bmatrix}\quad\xrightarrow{r=0.5}\quad M=\begin{bmatrix}0&1&0&0\\0&0&0&0\end{bmatrix}\tag{4}
$$

$$
s=\begin{bmatrix}1\\0\end{bmatrix},\quad M\begin{bmatrix}0\\1\\0\\0\end{bmatrix}=\begin{bmatrix}1\\0\end{bmatrix}\tag{5}
$$

The first query has one positive vote out of one. The second has zero votes out of zero, so it has no local probability. Coverage is $1/2$. A fallback label is a separate decision.

**Trace one matrix entry**

![Count the local votes before any fallback. Radius mask M (2 by 4) times One-hot labels (4 by 2) gives Votes MY (2 by 2). Row 2, column 2 gives 0.](../diagrams/matrix/12_radius_neighbors.svg)

The second row has zero votes for both classes. A zero in the positive column alone cannot distinguish an empty neighborhood from unanimous negatives.

**Key Assumptions:** Distances are comparable across regions and the radius represents useful similarity. Sparse regions may need abstention.

#### Further analysis

**How often will a radius query have no neighbors?**

A query lies at the center of a unit interval. Derive the smallest radius giving at least 95 percent coverage with ten independent uniform training points.

<details>
<summary>Worked argument</summary>

For $0\le r\le1/2$, one training point falls in the interval of radius $r$ with probability $2r$. All $n$ points miss independently. To keep the miss probability below or equal to $\delta$ we need

$$
P(N_r=0)=(1-2r)^n\le\delta\quad\Longleftrightarrow\quad r\ge(1-\delta^{1/n})/2.\tag{6}
$$

With $n=10$ and $\delta=.05$ this is about .129. At the left endpoint the available length is only $r$, so the same coverage requires twice the radius. A global radius can hide systematic differences in coverage.

</details>

[Full lecture and related problem](../lectures/12_radius_neighbors.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| radius | Maximum distance | Frequent empty sets | Distant points dilute votes |
| Minkowski p | Distance geometry | Smaller balls near 1 for fixed radius | Includes more diagonal points |

**Strengths (Pros):**

- Can detect unsupported queries
- Uses dense regions fully

**Weaknesses (Cons):**

- Sensitive to scaling
- Unstable counts near cutoff

**Time & Space Complexity:** Store the rows in $O(nd)$ time and space. A brute-force query costs $O(nd)$ time with up to $O(n)$ distance and neighbor storage.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Report both coverage and accuracy, then examine errors among covered rows separately from fallback cases.

**Before the experiment.** Where is the classifier missing local evidence, and which gaps disappear as the radius grows?

**Practice:** [Open the Colab notebook](../notebooks/12_radius_neighbors.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** High overall accuracy can come from a majority fallback even if most queries have no neighbors.
- **Related Topics:** [K-Nearest Neighbors (KNN)](11_knn.md) · [Gaussian Processes](15_gaussian_processes.md) · [Kernel SVM (RBF, Polynomial, Sigmoid)](21_kernel_svm.md)

#### Problems

1. Can a larger radius decrease coverage?
2. A query lies at the center of a unit interval. Derive the smallest radius giving at least 95 percent coverage with ten independent uniform training points.
3. Simulate independent training sets. Check the empty-neighborhood rate at your chosen radius and at half that radius.

<details>
<summary>Check your reasoning</summary>

No, every previously included point remains inside the larger ball. Accuracy can still fall when the extra neighbors have conflicting labels.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/12_radius_neighbors.ipynb)

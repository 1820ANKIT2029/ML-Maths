# 03.7c · Radial Basis Function Networks (RBF)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/42_rbf_network.md) · [Worked matrix example](../lectures/42_rbf_network.md#worked-matrix-example) · [Colab notebook](../notebooks/42_rbf_network.ipynb)

### 1. The Big Picture (What & Why)

**Can a few localized bumps approximate a curved function?**

- **What is it?** A radial basis network measures how close an input is to several centers. It combines those closeness scores to predict a value.
- **Why do we use it?** Global polynomial terms change predictions everywhere. Local responses let a center affect mainly nearby inputs.
- **Real-World Analogy:** A row of lamps lights nearby positions most strongly. The readout combines their brightness.
- **Best Used For:** Low-dimensional regression with smooth local patterns and a moderate number of representative centers.

### 2. How It Works (Intuition & Algorithm)

1. Standardize coordinates and learn centers from training inputs.
2. Turn each distance into a Gaussian activation.
3. Fit output weights by ridge regression. Apply the same centers and widths to new rows.

### 3. Visual / Diagram

```text
query -> distances [0, 1, 2] -> exp(-distance^2)
      -> responses [1, .368, .018] -> weighted sum
```

![A positive Gaussian at 0 with weight 4/3 and a negative Gaussian at 1 with weight −2/3 sum to 1 at zero and cancel at one.](../diagrams/42_rbf_network.svg)

*The visible dips come from signed readout weights. At the second center, contributions of +2/3 and −2/3 cancel exactly.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ C$ | $n\times d,\ m\times d$ | $n$ inputs $x_i$ and $m$ centers $c_j$ in the same $d$-dimensional space. |
| $u,\ v$ | $n\times1,\ m\times1$ | Squared lengths $u_i=x_i^\top x_i$ and $v_j=c_j^\top c_j$. |
| $D,\ \Phi$ | $n\times m$ | Squared distances and responses of the radial units. $\mathbf1_n,\mathbf1_m$ repeat rows or columns. |
| $\gamma,\ \lambda$ | $1$ | Inverse squared width factor and output penalty. $\gamma=1/(2\sigma^2)$ for Gaussian width $\sigma$. |
| $w,\ y,\ \Phi_*$ | $m\times1,\ n\times1,\ q\times m$ | Output weights, target vector and radial responses for $q$ new inputs. |

**Model / Hypothesis Equation (Normal Form):** $\hat f(x)=\sum_{j=1}^m w_j e^{-\gamma\|x-c_j\|^2}$ for centers $c_j$, weights $w_j$ and inverse width parameter $\gamma>0$.

**Loss / Objective Function:** For fixed centers minimize $\|y-\Phi w\|^2+\lambda\|w\|^2$ with ridge penalty $\lambda$ (alpha in the notebook). K-means separately minimizes squared distance to the nearest center.

**How the equations follow**

Expand the distance between an observation and a center. This explains the two repeated length vectors and the cross term $XC^\top$ in the distance matrix.

$$
D_{ij}=(x_i-c_j)^\top(x_i-c_j)=u_i+v_j-2x_i^\top c_j,\qquad\Phi_{ij}=e^{-\gamma D_{ij}}.\tag{1}
$$

At a center the response is one. One width away it falls to $e^{-1/2}$. Once centers and widths are fixed, only $w$ remains unknown. Setting $\Phi^\top(\Phi w-y)+\lambda w=0$ gives the regularized output solve, with $I_m$ the identity and no free intercept here.

**Matrix form**

$$
D=u\mathbf1_m^\top+\mathbf1_n v^\top-2XC^\top,\qquad \Phi=\exp(-\gamma D)\tag{2}
$$

$$
(\Phi^\top\Phi+\lambda I_m)w=\Phi^\top y,\qquad\hat y_*=\Phi_*w\tag{3}
$$

The distance formula expands $\|x_i-c_j\|^2=\|x_i\|^2+\|c_j\|^2-2x_i^\top c_j$. In floating point, clip tiny negative roundoff values to zero before computing the responses.

**Optimization / Update Rule:** Alternate nearest-center assignments and cluster means, then solve the small linear system above. The notebook’s quick fit fixes $\gamma=1$ in standardized coordinates.

**Worked example**

$$
X=C=\begin{bmatrix}0\\1\end{bmatrix},\quad D=\begin{bmatrix}0&1\\1&0\end{bmatrix},\quad \gamma=\log 2\tag{4}
$$

$$
\Phi=\begin{bmatrix}1&1/2\\1/2&1\end{bmatrix},\quad \Phi w=\begin{bmatrix}1\\0\end{bmatrix}\quad\Longrightarrow\quad w=\begin{bmatrix}4/3\\-2/3\end{bmatrix}\tag{5}
$$

Here $\lambda=0$ and the square design is invertible, so exact interpolation is possible. At $x=0.5$ both squared distances are $1/4$. The fitted output is $(2/3)2^{-1/4}$.

**Trace one matrix entry**

![Compute the induced similarity between examples. Radial features Φ (2 by 2) times Feature transpose (2 by 2) gives Induced kernel (2 by 2). Row 1, column 2 gives 1.](../diagrams/matrix/42_rbf_network.svg)

The two feature rows have dot product $1(1/2)+(1/2)1=1$. The original radial similarity between the two inputs was only 1/2.

**Key Assumptions:** Euclidean distance should reflect similarity and centers should cover future queries. Local responses weaken far from the training domain.

#### Further analysis

**What happens when two radial centers almost coincide?**

For two Gaussian basis functions evaluated at their own centers, derive the condition number in terms of separation and width. Explain why large widths make a difference of responses hard to fit.

<details>
<summary>Worked argument</summary>

Let the centers be distance $d>0$ apart and let $s>0$ be the width. The cross activation is $a=\exp(-d^2/(2s^2))$. At the centers the design is

$$
\Phi=\begin{bmatrix}1&a\\a&1\end{bmatrix},\qquad \kappa_2(\Phi)=\frac{1+a}{1-a}.\tag{6}
$$

The sum direction has eigenvalue $1+a$ and the difference direction has eigenvalue $1-a$. Both are positive, hence also singular values. When $d/s$ approaches zero the latter vanishes. Fitting opposite responses then requires large coefficients of opposite signs.

</details>

[Full lecture and related problem](../lectures/42_rbf_network.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| n_clusters | Number of centers | Gaps in coverage | Redundant features |
| gamma | Inverse squared width | Nearly constant responses | Very narrow spikes |
| alpha | Readout penalty | Unstable slopes | Weak predictions |

**Strengths (Pros):**

- Simple output solve
- Controllable number of centers

**Weaknesses (Cons):**

- Distance-sensitive
- Weak extrapolation

**Time & Space Complexity:** For one K-means start with $I$ iterations, training takes $O(Inmd+nm^2+m^3)$ time and $O(nm+md+m^2)$ extra space. Predict in $O(md)$ time with $O(md)$ model storage.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator. K-means learns the centers using only training rows.

**Sanity Check:** Plot a few activation curves and the fitted sum. Check whether every validation point activates at least one center appreciably.

**Before the experiment.** Decompose the prediction into signed contributions. Why can the fitted response be zero at a point where both units are active?

**Practice:** [Open the Colab notebook](../notebooks/42_rbf_network.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** K-means transform returns distances. Square them before applying the Gaussian exponential.
- **Related Topics:** [Kernel Ridge Regression](22_kernel_ridge.md) · [Multi-layer Perceptron (MLP)](41_mlp.md) · [Extreme Learning Machines (ELM)](43_elm.md)

#### Problems

1. Why can a network with positive hidden responses predict zero or a negative number?
2. For two Gaussian basis functions evaluated at their own centers, derive the condition number in terms of separation and width. Explain why large widths make a difference of responses hard to fit.
3. Compute the singular-value ratio for three widths at fixed separation and compare with the analytical expression.

<details>
<summary>Check your reasoning</summary>

The readout weights are signed. At the second center the terms $2/3$ and $-2/3$ cancel exactly.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/42_rbf_network.ipynb)

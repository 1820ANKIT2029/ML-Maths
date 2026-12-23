# 03.3d · Linear Discriminant Analysis (LDA)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/16_lda.md) · [Worked matrix example](../lectures/16_lda.md#worked-matrix-example) · [Colab notebook](../notebooks/16_lda.ipynb)

### 1. The Big Picture (What & Why)

**Why does one shared covariance turn bell-shaped densities into straight decision boundaries?**

- **What is it?** LDA describes each class as a cloud around its own center, giving every cloud the same shape and orientation. Its decision boundaries are straight lines or planes.
- **Why do we use it?** Separate covariance estimates are noisy in small classes. Pooling within-class variation shares evidence across labels.
- **Real-World Analogy:** Compare distances to several centers using the same stretched ruler.
- **Best Used For:** Continuous classification features with compact clouds of similar shape, such as measurements of flower species.

### 2. How It Works (Intuition & Algorithm)

1. Group training rows by class and estimate priors and means.
2. Pool within-class variation and solve for one direction per class.
3. Add the prior and center correction to each score and choose its maximum.

### 3. Visual / Diagram

```text
class A  ( / / )    |    ( / / )  class B
        shared shape | linear boundary
```

![Two Gaussian densities centered at 0 and 2, both with variance 2, meet at 1. A higher prior for class 0 shifts the boundary to 2.10.](../diagrams/16_lda.svg)

*With equal priors, the density crossing is the decision boundary. With priors 0.75 and 0.25, the boundary shifts to 1 + log 3 even though both densities stay fixed.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ x_i$ | $n\times d,\ d\times1$ | $n$ observations with $d$ features and a single observation as a column. |
| $\mu_c,\ M$ | $d\times1,\ K\times d$ | Class center and the matrix whose $c$th row is $\mu_c^\top$ for each of $K$ classes. |
| $\Sigma,\ W$ | $d\times d,\ d\times K$ | Shared within-class covariance and the linear scoring directions. $\Sigma^{-1}$ weights deviations by precision. |
| $\pi,\ b$ | $K\times1$ | Prior class probabilities and offsets in the linear score. |
| $S,\ \hat c_i$ | $n\times K,\ 1$ | One score per row and class, and the index of the largest score in row $i$. |

**Model / Hypothesis Equation (Normal Form):** $X_i\mid Y_i=c\sim\mathcal N(\mu_c,\Sigma)$ with mean $\mu_c$. Predict the largest log posterior up to a shared constant.

**Loss / Objective Function:** Maximize $\sum_i[\log\pi_{y_i}+\log\mathcal N(x_i;\mu_{y_i},\Sigma)]$, where $\mathcal N$ denotes a Gaussian density.

**How the equations follow**

For a Gaussian density $\mathcal N$, take the log of prior times density. Dropping class-independent constants gives $\log\pi_c-\tfrac12(x-\mu_c)^\top\Sigma^{-1}(x-\mu_c)$. Expand the square.

$$
-\tfrac12 x^\top\Sigma^{-1}x+x^\top\Sigma^{-1}\mu_c-\tfrac12\mu_c^\top\Sigma^{-1}\mu_c+\log\pi_c.\tag{1}
$$

The Gaussian normalization and the determinant of $\Sigma$ also cancel because every class uses the same covariance. The first term is common to every class. The only surviving term that depends on $x$ is linear. Solve for $W_{:c}=\Sigma^{-1}\mu_c$ and collect the remaining terms in $b_c$. Adding $\mathbf1_n b^\top$ repeats these offsets on every row.

**Matrix form**

$$
\Sigma W=M^\top,\quad b_c=\log\pi_c-\tfrac12\mu_c^\top W_{:c}\tag{2}
$$

$$
S=XW+\mathbf1_n b^\top,\qquad \hat c_i=\arg\max_c S_{ic}\tag{3}
$$

**Optimization / Update Rule:** Set $\pi_c=n_c/n$ for class size $n_c$, average each class and pool centered outer products divided by $n$ for maximum likelihood. The notebook’s quick fit shrinks the pooled covariance for stability.

**Worked example**

$$
X=\begin{bmatrix}0.5\\1.5\end{bmatrix},\quad M=\begin{bmatrix}0\\2\end{bmatrix},\quad \Sigma=[2],\quad W=\begin{bmatrix}0&1\end{bmatrix}\tag{4}
$$

$$
S=\begin{bmatrix}0&0.5\\0&1.5\end{bmatrix}+\begin{bmatrix}0&-1\\0&-1\end{bmatrix}=\begin{bmatrix}0&-0.5\\0&0.5\end{bmatrix}\tag{5}
$$

Equal priors allow us to omit their common log value. The first row goes to class 0 and the second to class 1. The columns tie at $x=1$.

**Trace one matrix entry**

![Turn two measurements into class scores. Measurements X (2 by 1) times Class weights W (1 by 2) gives Before biases (2 by 2). Row 2, column 2 gives 3/2.](../diagrams/matrix/16_lda.svg)

Add the second class bias of −1 after this multiplication. The second row then favors class one by 0.5.

**Key Assumptions:** Roughly Gaussian classes with common covariance and a stable covariance solve.

#### Further analysis

**When is a linear discriminant just a nearest-center rule?**

Derive the nearest-center interpretation under equal priors and shared positive definite covariance. Give a point whose class changes under ordinary Euclidean distance.

<details>
<summary>Worked argument</summary>

Let $\Sigma=LL^\top$ be the common covariance with invertible triangular factor $L$. Set $z=L^{-1}x$ and $c_k=L^{-1}\mu_k$ for class mean $\mu_k$. Equal priors remove the remaining class offsets.

$$
(x-\mu_k)^\top\Sigma^{-1}(x-\mu_k)=\|z-c_k\|^2.\tag{6}
$$

With covariance $\operatorname{diag}(9,1)$ and means $(0,0),(3,2)$, the point $(3,0)$ is two units from the second center and three from the first. After whitening these distances become two and one. The noisier first coordinate has less influence.

</details>

[Full lecture and related problem](../lectures/16_lda.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| shrinkage | Covariance stabilization | Noisy inverse | Loses correlations |
| Class prior | Class preference | Misses rare events | Too many positives |

**Strengths (Pros):**

- Efficient linear scoring
- Shares statistical strength

**Weaknesses (Cons):**

- Misses class-specific spreads
- Sensitive to outliers

**Time & Space Complexity:** Fit in $O(nd^2+d^3+Kd^2)$ time with $O(d^2+Kd)$ summary storage. Precomputed scores need $O(Kd)$ time and model space per classifier.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Use continuous features, impute missing values within folds and remove redundant columns. Scaling affects shrinkage toward the identity.

**Sanity Check:** Compare class-wise recall with QDA on the same folds. Inspect whether within-class scatter has similar orientations.

**Before the experiment.** Keep both distributions fixed. How far does the decision boundary move when the first class becomes three times as common?

**Practice:** [Open the Colab notebook](../notebooks/16_lda.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Pooling the total covariance without subtracting each class mean mixes between-class variation into the noise estimate.
- **Related Topics:** [Quadratic Discriminant Analysis (QDA)](17_qda.md) · [Naive Bayes (Gaussian, Multinomial, Bernoulli)](13_naive_bayes.md) · [Softmax Regression](06_softmax_regression.md)

#### Problems

1. Why use within-class covariance rather than the covariance of all raw rows?
2. Derive the nearest-center interpretation under equal priors and shared positive definite covariance. Give a point whose class changes under ordinary Euclidean distance.
3. Whiten with a Cholesky factor and compare the resulting distances with Gaussian discriminant scores.

<details>
<summary>Check your reasoning</summary>

Pooling residuals around each class center estimates the spread inside a class. Global covariance also includes the separation between centers.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/16_lda.ipynb)

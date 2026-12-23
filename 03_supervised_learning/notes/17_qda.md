# 03.3e · Quadratic Discriminant Analysis (QDA)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/17_qda.md) · [Worked matrix example](../lectures/17_qda.md#worked-matrix-example) · [Colab notebook](../notebooks/17_qda.ipynb)

### 1. The Big Picture (What & Why)

**Could both tails of a measurement belong to the same class?**

- **What is it?** QDA lets each class have its own center, spread and orientation. This allows curved boundaries between classes.
- **Why do we use it?** A shared covariance misses label information in the spread itself. Separate covariances can distinguish classes with the same center.
- **Real-World Analogy:** A moderate reading suits a precise instrument while extreme readings suggest a noisier one.
- **Best Used For:** Numeric classification with ample examples per class and different spreads, such as operating regimes.

### 2. How It Works (Intuition & Algorithm)

1. Estimate each class mean, prior and covariance.
2. Measure distance using each class's own covariance and penalize its volume.
3. Add log priors and pick the largest score.

### 3. Visual / Diagram

```text
same center, two widths
broad wins  | narrow wins | broad wins
------------+------0------+------------> x
```

![A narrow unit Gaussian dominates near zero. A Gaussian with standard deviation 2 dominates beyond the two crossings at about ±1.36.](../diagrams/17_qda.svg)

*With equal priors, classify the middle region as narrow and both tails as broad. The means alone contain no information about the class.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Each input has $d$ features. The subscript $c$ selects the class whose center and covariance define the distance.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ \mu_c$ | $n\times d,\ d\times1$ | $n$ feature rows and the mean vector for class $c$ among $K$ classes. |
| $\pi_c,\ \Sigma_c$ | $1,\ d\times d$ | Prior probability and covariance specific to class $c$. The determinant measures the squared volume scale. |
| $R_c,\ U_c$ | $n\times d,\ d\times n$ | Centered rows and their precision-weighted versions stored as columns. |
| $d_c^2,\ S$ | $n\times1,\ n\times K$ | Squared distances to class $c$ in covariance-adjusted units and the score table. Choose the largest score in each row. |
| $\odot,\ \mathbf1_d$ | $\text{operation},\ d\times1$ | Multiply corresponding entries, then multiply by the ones vector to sum each row. |

**Model / Hypothesis Equation (Normal Form):** $X_i\mid Y_i=c\sim\mathcal N(\mu_c,\Sigma_c)$ with class mean $\mu_c$, covariance $\Sigma_c$ and prior $\pi_c$.

**Loss / Objective Function:** Maximize $\sum_i\log[\pi_{y_i}\mathcal N(x_i;\mu_{y_i},\Sigma_{y_i})]$. Here $\mathcal N$ is a Gaussian density and $y_i$ selects the observed class. The log determinant accounts for how thinly each class spreads its probability mass.

**How the equations follow**

For input $x$, write $r=x-\mu_c$. The log Gaussian density adds a distance cost and a volume cost to the log prior.

$$
S_c(x)=\log\pi_c-\tfrac12\log\det\Sigma_c-\tfrac12r^\top\Sigma_c^{-1}r.\tag{1}
$$

Along a high-variance direction the same displacement costs less, but the determinant makes a diffuse class less concentrated near its center. Because $\Sigma_c$ varies by class, the quadratic terms generally survive when comparing two scores.

For all rows use $R_c=X-\mathbf1_n\mu_c^\top$ and solve $\Sigma_c U_c=R_c^\top$. Take the dot product of each residual with its weighted version.

**Matrix form**

$$
d_c^2=(R_c\odot U_c^\top)\mathbf1_d\tag{2}
$$

$$
S_{:c}=(\log\pi_c-\tfrac12\log\det\Sigma_c)\mathbf1_n-\tfrac12d_c^2\tag{3}
$$

**Optimization / Update Rule:** Use class frequencies and means. For class size $n_c$ divide the within-class scatter by $n_c$ for maximum likelihood or $n_c-1$ for sample covariance. Regularize toward identity before scoring.

**Worked example**

$$
X=\begin{bmatrix}0\\2\end{bmatrix},\quad \Sigma_0=[1],\quad \Sigma_1=[4],\quad \mu_0=\mu_1=0\tag{4}
$$

$$
[d_0^2,d_1^2]=\begin{bmatrix}0&0\\4&1\end{bmatrix},\quad S=\begin{bmatrix}0&-\log 2\\-2&-\log 2-0.5\end{bmatrix}\tag{5}
$$

With equal priors, drop their shared log term. The narrow class wins at zero. At 2 the broad score is about −1.193, which exceeds −2. A distinct covariance per class needs more training data.

**Trace one matrix entry**

![Scale residuals by class precision. Centered rows (2 by 1) times Two precisions (1 by 2) gives Scaled residuals (2 by 2). Row 2, column 2 gives 1/2.](../diagrams/matrix/17_qda.svg)

Multiply the highlighted value by its original residual 2 to obtain the squared distance for the broad class.

**Key Assumptions:** Within-class distributions are roughly Gaussian and each class has enough data to estimate its covariance.

#### Further analysis

**Can a single Gaussian class own both tails?**

Compare centered Gaussians with standard deviations 1 and 2 and equal priors. Find every decision boundary and determine which class wins between them.

<details>
<summary>Worked argument</summary>

For the narrow density $p_1$ and broad density $p_2$, the common normalizing constant cancels while the scale ratio remains.

$$
\log\frac{p_1(x)}{p_2(x)}=\log 2-\frac{3x^2}{8}.\tag{6}
$$

The narrow class wins for $|x|<\sqrt{8\log(2)/3}$. Farther away its faster exponential decay favors the broad class on both sides. A single affine score in one dimension cannot make this pair of class changes.

</details>

[Full lecture and related problem](../lectures/17_qda.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| reg_param | Identity shrinkage | Singular small classes | Erases shape differences |
| Class prior | Preference for a class | Low recall | Excess false positives |

**Strengths (Pros):**

- Curved boundaries
- Uses differences in spread

**Weaknesses (Cons):**

- Many covariance parameters
- Sensitive to small classes

**Time & Space Complexity:** Fit in $O(nd^2+Kd^3)$ time with $O(Kd^2)$ storage for $K$ classes. Predict in $O(Kd^2)$ time with $O(d)$ scratch per class.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Use continuous features, impute missing values within folds and remove redundant columns. Scaling affects shrinkage toward the identity.

**Sanity Check:** Plot predicted regions in two dimensions. Compare held-out accuracy with LDA to justify the extra flexibility.

**Before the experiment.** At what lengths does the broader machine become more likely? Compare the height and width of the two densities.

**Practice:** [Open the Colab notebook](../notebooks/17_qda.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Selecting the closest Mahalanobis center alone omits the determinant penalty and class priors.
- **Related Topics:** [Linear Discriminant Analysis (LDA)](16_lda.md) · [Mixture Discriminant Analysis](18_mixture_discriminant_analysis.md) · [Kernel SVM (RBF, Polynomial, Sigmoid)](21_kernel_svm.md)

#### Problems

1. Why is the determinant term essential?
2. Compare centered Gaussians with standard deviations 1 and 2 and equal priors. Find every decision boundary and determine which class wins between them.
3. Evaluate both log densities at the derived roots and at three points spanning the decision regions.

<details>
<summary>Check your reasoning</summary>

It lowers the peak density of a broad distribution. Without it, the broad class would win at every nonzero input in this example.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/17_qda.ipynb)

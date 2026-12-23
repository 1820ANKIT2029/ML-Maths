# 03.3f · Mixture Discriminant Analysis

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/18_mixture_discriminant_analysis.md) · [Worked matrix example](../lectures/18_mixture_discriminant_analysis.md#worked-matrix-example) · [Colab notebook](../notebooks/18_mixture_discriminant_analysis.ipynb)

### 1. The Big Picture (What & Why)

**What if one label contains two distinct populations separated by the other class?**

- **What is it?** Mixture discriminant analysis describes each class with several smaller groups. A prediction adds up the evidence from every group belonging to the same class.
- **Why do we use it?** One Gaussian per label can put the highest density in an empty gap. Several components capture separated groups.
- **Real-World Analogy:** A city has several busy neighborhoods. Add their contributions to estimate city-level activity.
- **Best Used For:** Labeled continuous data with subpopulations, such as one activity recorded by several sensor types.

### 2. How It Works (Intuition & Algorithm)

1. Split training observations by their known classes.
2. Within each class alternate soft component assignments and weighted parameter fits.
3. Sum component densities, weight by class frequency and compare classes.

### 3. Visual / Diagram

```text
class A: mode 1 + mode 2 -> prior * density A --+
class B: mode 1 + mode 2 -> prior * density B --+-> normalize
```

![An equal mixture of two normal densities centered at −2 and 2 competes with a single class centered at zero. The two outer regions favor the mixture.](../diagrams/18_mixture_discriminant_analysis.svg)

*At zero, class B is more likely. At either outer peak, class A wins. Its average input is zero even though its density there is low.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $F_c,\ a_c$ | $n\times m_c,\ m_c\times1$ | Component densities on $n$ inputs and mixing weights for the $m_c$ groups of class $c$. |
| $u_c,\ R_c$ | $n\times1,\ n\times m_c$ | Density within the class and conditional probabilities of membership in its components. |
| $\pi_c,\ S,\ P$ | $1,\ n\times K,\ n\times K$ | Class prior, prior-weighted density scores and normalized probabilities across $K$ classes. |
| $\mu_{cj},\ \Sigma_{cj}$ | $d\times1,\ d\times d$ | Mean and covariance of component $j$ in class $c$ for $d$ features. |
| $\operatorname{diag}(u_c)$ | $n\times n$ | Diagonal matrix with entries from $u_c$. Its inverse divides rows by their totals. |

**Model / Hypothesis Equation (Normal Form):** $p(x\mid c)=\sum_j a_{cj}\mathcal N(x;\mu_{cj},\Sigma_{cj})$ with nonnegative weights summing to one, component means $\mu_{cj}$ and covariances $\Sigma_{cj}$.

**Loss / Objective Function:** Maximize $\sum_i\log[\pi_{y_i}p(x_i\mid y_i)]$ for class priors $\pi_c$. A covariance floor prevents collapse onto individual examples.

**How the equations follow**

Training labels specify the class but leave the component unknown. For each row belonging to class $c$, divide $a_{cj}F_{c,ij}$ by the class density $u_{c,i}$ to get responsibility $R_{c,ij}$. This is a fractional assignment.

$$
N_{cj}=\sum_{i:y_i=c}R_{c,ij},\qquad \mu_{cj}^{\rm new}=\frac{\sum_{i:y_i=c}R_{c,ij}x_i}{N_{cj}}.\tag{1}
$$

The effective count $N_{cj}$ replaces an ordinary count. For $n_c$ training rows of class $c$, update $a_{cj}=N_{cj}/n_c$. Use the same weights on centered outer products to update covariance. At prediction time compare classes by summing components within each class first. Then divide each row of $S$ by its sum $S\mathbf1_K$.

**Matrix form**

$$
u_c=F_ca_c,\quad R_c=\operatorname{diag}(u_c)^{-1}F_c\operatorname{diag}(a_c)\tag{2}
$$

$$
S=[\pi_1u_1,\ldots,\pi_Ku_K],\qquad P=\operatorname{diag}(S\mathbf1_K)^{-1}S\tag{3}
$$

**Optimization / Update Rule:** Expectation-maximization (EM) alternates responsibilities $R_c$ and weighted means and covariances. Set each weight to its column sum of responsibilities divided by class size. Repeat until likelihood stabilizes.

**Worked example**

$$
F_A=\begin{bmatrix}e^{-2}&e^{-2}\\e^{-8}&1\end{bmatrix},\quad a_A=\begin{bmatrix}1/2\\1/2\end{bmatrix}\tag{4}
$$

$$
[u_A,u_B]=\begin{bmatrix}e^{-2}&1\\(1+e^{-8})/2&e^{-2}\end{bmatrix}\tag{5}
$$

The queries are 0 and 2. Class A has unit-variance components centered at −2 and 2, and B has one at 0. A shared density factor cancels. With equal priors the first row selects B and the second selects A.

**Trace one matrix entry**

![One M-step with fractional membership. Responsibilities  Rᵀ (2 by 3) times Locations (3 by 1) gives Weighted sums (2 by 1). Row 1, column 1 gives −2.](../diagrams/matrix/18_mixture_discriminant_analysis.svg)

These illustrative responsibilities include hard assignments. Divide each weighted sum by the corresponding row sum of the left matrix.

**Key Assumptions:** Enough rows support each component. Labels are known and a finite Gaussian mixture approximates each class.

#### Further analysis

**Does the most likely component identify the most likely class?**

At one input, two components of class A contribute joint density values .26 and .25. The only component of B contributes .49. Compare class prediction with component prediction.

<details>
<summary>Worked argument</summary>

Let $u_j=p(x,z=j)$ include all prior weights for component $j$. Let $M_{jk}$ equal one when component $j$ belongs to class $k$ and zero otherwise. Marginalization gives

$$
P(Y=k\mid x)=\frac{(M^\top u)_k}{\mathbf1^\top u}.\tag{6}
$$

Class A wins .51 to .49 while the largest single contribution belongs to B. Given class A, its two responsibilities are $.26/.51$ and $.25/.51$. They sum to one within A, unlike the original joint contributions.

</details>

[Full lecture and related problem](../lectures/18_mixture_discriminant_analysis.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| n_components | Modes per class | Merges distinct groups | Fits isolated rows |
| reg_covar | Variance floor | Near-singular fits | Blurs small groups |

**Strengths (Pros):**

- Captures multiple modes
- Produces class probabilities

**Weaknesses (Cons):**

- Local optima
- Costly in many dimensions

**Time & Space Complexity:** For $m$ full components per class, $d$ features and $n$ training rows, one iteration costs $O(nmd^2+Kmd^3)$ time and $O(nm+Kmd^2)$ space. One query takes $O(Kmd^2)$ time with the stored factors.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Compare validation log loss across component counts and random starts. Inspect components with tiny effective sample sizes.

**Before the experiment.** With the two gift modes rescaled to −2 and 2, where does a single Gaussian with the same mean and variance put the most density?

**Practice:** [Open the Colab notebook](../notebooks/18_mixture_discriminant_analysis.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Taking only the single best component can reverse the winning class. Sum within each class first.
- **Related Topics:** [Quadratic Discriminant Analysis (QDA)](17_qda.md) · [Linear Discriminant Analysis (LDA)](16_lda.md) · [Naive Bayes (Gaussian, Multinomial, Bernoulli)](13_naive_bayes.md)

#### Problems

1. Which probabilities sum to one within each row?
2. At one input, two components of class A contribute joint density values .26 and .25. The only component of B contributes .49. Compare class prediction with component prediction.
3. Aggregate component scores with a membership matrix. Recover class probabilities and the conditional responsibilities within A.

<details>
<summary>Check your reasoning</summary>

Rows of $R_c$ sum over components of one class. Rows of $P$ sum over classes. The entrywise densities in $F_c$ are not probabilities over components.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/18_mixture_discriminant_analysis.ipynb)

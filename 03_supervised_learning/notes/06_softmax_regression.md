# 03.1f · Softmax Regression

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/06_softmax_regression.md) · [Worked matrix example](../lectures/06_softmax_regression.md#worked-matrix-example) · [Colab notebook](../notebooks/06_softmax_regression.ipynb)

### 1. The Big Picture (What & Why)

**How do three competing classes share one unit of probability?**

- **What is it?** Softmax regression assigns one probability to each possible class. The probabilities sum to one, and the highest one gives the predicted label.
- **Why do we use it?** Independent binary decisions can select several labels for one flower. A shared denominator makes the classes compete for one unit of probability.
- **Real-World Analogy:** Each candidate gets a share of a fixed vote total.
- **Best Used For:** Single-label classification with several categories, such as species from petal and sepal measurements.

### 2. How It Works (Intuition & Algorithm)

1. Build a score vector with one entry per class.
2. Subtract its maximum for numerical stability and normalize exponentials.
3. Fit by reducing the log loss of the true classes. Return the largest probability.

### 3. Visual / Diagram

```text
row -> logits [0, log(2), 0] -> exp [1, 2, 1]
    -> divide by 4 -> [0.25, 0.50, 0.25] -> class 2
```

![Softmax exponentiates logits 0, log 2 and 0 to weights 1, 2 and 1. Dividing by their sum gives 25%, 50% and 25%.](../diagrams/06_softmax_regression.svg)

*The score difference log 2 gives Shipping twice the weight of either rival. All three probabilities use the same denominator.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. The classes are indexed by $k=1,\ldots,K$. The softmax acts separately on each row of scores.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ W$ | $n\times d,\ K\times d$ | $n$ examples, $d$ features including a constant, and one weight row $w_k^\top$ per class. |
| $Z,\ P,\ Y$ | $n\times K$ | Scores, probabilities and one-hot targets. $Y_{ik}=1$ only for the correct class of example $i$. |
| $x_i,\ y_i$ | $d\times1,\ 1$ | Input vector and index of its correct class. |
| $L,\ \nabla_W L$ | $1,\ K\times d$ | Mean cross-entropy and its derivatives, one per weight. |
| $\eta,\ \lambda,\ C$ | $1$ | Step size, squared-weight penalty and inverse penalty setting. $\Vert \cdot\Vert _F^2$ sums squared matrix entries. |

**Model / Hypothesis Equation (Normal Form):** $P(y_i=k\mid x_i)=\operatorname{softmax}(Wx_i)_k$ with one weight row per class.

**Loss / Objective Function:** $L$ averages the negative log probability of each correct label. L2 adds $\lambda\|W_{\rm slopes}\|_F^2/2$, the sum of squared slopes times $\lambda/2$, with $\lambda=1/(nC)$ for unit weights.

**How the equations follow**

For one row, exponentials turn every score into a positive weight. Dividing by their sum guarantees that the probabilities add to one. Subtracting the same constant from all scores leaves these ratios unchanged.

$$
\ell_i=-\log P_{i,y_i}=-Z_{i,y_i}+\log\sum_{j=1}^K e^{Z_{ij}},\qquad\frac{\partial\ell_i}{\partial Z_{ik}}=P_{ik}-Y_{ik}.\tag{1}
$$

The first term contributes $-1$ for the true class only. The logarithm contributes the predicted probability for every class. Multiply these errors by the features. The product $(K\times n)(n\times d)$ gives one gradient row for each class.

**Matrix form**

$$
Z=XW^\top,\qquad P_{ik}=\frac{e^{Z_{ik}}}{\sum_{j=1}^K e^{Z_{ij}}}\tag{2}
$$

$$
L=-\tfrac1n\sum_{i,k}Y_{ik}\log P_{ik},\qquad \nabla_W L=\tfrac1n(P-Y)^\top X\tag{3}
$$

**Optimization / Update Rule:** Take $W\leftarrow W-\eta\nabla_W L$ with step size $\eta$, adding $\lambda W_{\rm slopes}$ to the slope gradient when penalized. L-BFGS uses the same derivatives.

**Worked example**

$$
Z=\begin{bmatrix}0&\log 2&0\\0&0&0\end{bmatrix},\quad \exp(Z)=\begin{bmatrix}1&2&1\\1&1&1\end{bmatrix}\tag{4}
$$

$$
P=\begin{bmatrix}1/4&1/2&1/4\\1/3&1/3&1/3\end{bmatrix}\tag{5}
$$

Divide the first row by 4 and the second by 3. If the first case belongs to class three, its unaveraged score gradient is $(1/4,1/2,-3/4)$. Its entries sum to zero.

**Trace one matrix entry**

![Sum classification errors for each bias. Transposed errors (3 by 2) times Ones (2 by 1) gives Bias sum (3 by 1). Row 2, column 1 gives 5/6.](../diagrams/matrix/06_softmax_regression.svg)

Both rows allocate probability to the second class even though neither target does. Descent lowers that bias.

**Key Assumptions:** Each row has one class and pairwise log odds are linear in the features. Adding the same offset to all scores leaves probabilities unchanged.

#### Further analysis

**Which direction can a softmax model never identify?**

Show that the softmax log-loss Hessian has a zero eigenvalue. For finite scores, characterize all its null vectors.

<details>
<summary>Worked argument</summary>

Let $p$ be the class probabilities for one example and $v$ any perturbation of its scores. The curvature is $H=\operatorname{diag}(p)-pp^\top$. With $\bar v=\sum_jp_jv_j$,

$$
v^\top Hv=\sum_jp_jv_j^2-\bar v^2=\sum_jp_j(v_j-\bar v)^2.\tag{6}
$$

Every finite score gives a positive probability. Thus curvature vanishes exactly for constant shifts. Fixing a reference logit removes this ambiguity because scores then specify differences from a known origin.

</details>

[Full lecture and related problem](../lectures/06_softmax_regression.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| C | Inverse L2 strength | Probabilities too flat | Overconfident fits |
| max_iter | Solver budget | May fail to converge | Higher worst-case runtime |

**Strengths (Pros):**

- Coherent class probabilities
- One joint fit

**Weaknesses (Cons):**

- Linear pairwise boundaries
- Scores grow with class count

**Time & Space Complexity:** $T$ passes take $O(TndK)$ time and $O(nK+dK)$ extra space. One prediction costs $O(dK)$ time and $O(dK)$ model space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Verify probability rows sum to one. Inspect a confusion matrix to identify the most frequently confused pair.

**Before the experiment.** Sweep just the returns score. What happens to the other teams when one team's probability rises?

**Practice:** [Open the Colab notebook](../notebooks/06_softmax_regression.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Softmax is inappropriate for independent tags that can occur together.
- **Related Topics:** [Logistic Regression](05_logistic_regression.md) · [Linear Discriminant Analysis (LDA)](16_lda.md) · [Multi-layer Perceptron (MLP)](41_mlp.md)

#### Problems

1. Why is subtracting the largest score in each row safe?
2. Show that the softmax log-loss Hessian has a zero eigenvalue. For finite scores, characterize all its null vectors.
3. Form a three-class Hessian. Test the constant direction, its numerical rank, and a nonconstant direction.

<details>
<summary>Check your reasoning</summary>

All exponentials in that row acquire the same positive factor, which cancels during normalization. The largest exponential becomes one.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/06_softmax_regression.ipynb)

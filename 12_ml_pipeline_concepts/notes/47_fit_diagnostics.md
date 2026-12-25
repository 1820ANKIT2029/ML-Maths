# 12.15a–d · Diagnosing Underfitting and Overfitting

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/47_fit_diagnostics.md) · [Lecture](../lectures/47_fit_diagnostics.md) · [Notebook](../notebooks/47_fit_diagnostics.ipynb)

### 1. The Big Picture (What & Why)

**What experiment would tell us whether more training data will help?**

High training and validation errors suggest the current recipe cannot capture the signal, or optimization has stalled. Low training error and substantially worse validation error suggest sensitivity to the training set. Inspect both curves against a meaningful baseline.

### 2. How It Works (Intuition & Algorithm)

~~~text
Match scoring conventions on train and validation
      |
      v
Sweep capacity on fixed folds and inspect both curves
      |
      v
Vary sample size before choosing a remedy
~~~

| Method or check | How to use it |
|---|---|
| **Underfit signal** | Compare both losses to a simple baseline and a plausible noise floor. |
| **Optimization check** | Inspect convergence and fit a small clean subset. |
| **Underfit remedies** | Improve features, allow interactions or reduce excessive shrinkage. |
| **Overfit signal** | Watch validation worsen while training improves. |
| **Overfit remedies** | Limit depth, require larger leaves, regularize or obtain more independent examples. |
| **Data audit** | Check duplicated entities, distribution shifts and inconsistent scoring. |

### 3. Visual / Diagram

![Diagnosing Underfitting and Overfitting · Depth three minimizes validation error in this example. Deeper trees mainly improve their fit to observed cases.](../diagrams/47_fit_diagnostics.svg)

Depth three minimizes validation error in this example. Deeper trees mainly improve their fit to observed cases.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $M$ | K by n indicator of validation membership |
| $E$ | K by n squared residuals, each row from a different fold fit |
| $T$ | training membership for complementary folds |
| $d_V,d_T$ | validation and training sizes by fold |
| $g$ | K-vector of validation minus training losses |

$$
E_{ki}=(y_i-\hat f_k(x_i))^2,\qquad T=\mathbf1_K\mathbf1_n^\top-M\tag{1}
$$

The fitted function for fold k sees only training members. Elementwise multiplication $\odot$ masks each loss. Row sums divided by positive membership counts give comparable fold means.

$$
r(A)=\operatorname{diag}(A\mathbf1_n)^{-1}(A\odot E)\mathbf1_n,\qquad g=r(M)-r(T)\tag{2}
$$

Use $A=M$ or $T$, so $d_V=M\mathbf1_n$ and $d_T=T\mathbf1_n$. A small gap can coexist with poor predictions. Match evaluation mode, data scale and loss definitions before interpreting the gap.

#### Worked example

Multiply **Train and validation losses** by **Gap contrast**. Predict the shape of **Generalization gaps** and compute its top-left entry.

![Train and validation losses times Gap contrast gives Generalization gaps](../diagrams/matrix/47_fit_diagnostics.svg)

$$
\begin{bmatrix}9/10&1\\3/10&2/5\\1/100&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\1\end{bmatrix}=\begin{bmatrix}1/10\\1/10\\69/100\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(-1) + (1)(1)=1/10$. The first two settings have equal gaps of 0.1. Only the second predicts well relative to the other candidates. The final gap is 0.69.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tree depth | partition complexity | misses interactions | fits noise in small leaves |

**Strength.** Joint curves distinguish different patterns of failure.

**Assumptions and limitations.** Distribution shift and leakage can distort the gap.

**Time and space.** For m capacities and K splits train $mK$ models. Store $O(mK)$ aggregate scores. Tree inference takes time proportional to depth.

### 6. Practical Checks & Companion Notebook

**Experiment.** Sweep tree depth on matched folds. Compare train and validation MSE, then assess the chosen depth once.

**Sanity check.** Inspect whether the validation minimum occurs before the training minimum. A flat minimum favors a simpler model when costs matter.

[Open the problem set](../notebooks/47_fit_diagnostics.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does a negative gap prove leakage?**

<details>
<summary>Worked solution</summary>

No. Validation may be easier by chance. Training-time augmentation, dropout or penalties can also make the reported training objective larger.

</details>

**Related topics.** [Cross-Validation Best Practices](../notes/32_cv_practice.md) · [Bias, Variance and Modern Learning Curves](../notes/46_bias_variance.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Curves](https://scikit-learn.org/stable/modules/learning_curve.html) · [Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

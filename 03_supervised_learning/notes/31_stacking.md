# 03.6d · Stacking (Stacked Generalization)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/31_stacking.md) · [Worked matrix example](../lectures/31_stacking.md#worked-matrix-example) · [Colab notebook](../notebooks/31_stacking.ipynb)

### 1. The Big Picture (What & Why)

**How can one learner combine other models without learning from their memorized answers?**

- **What is it?** Stacking trains a second model to combine predictions from several base models. It learns from predictions made on rows that each base fit had to leave out.
- **Why do we use it?** An equal average ignores which model is more informative. A second learner can estimate how to combine their predictions using held-out evidence.
- **Real-World Analogy:** A referee learns how much to trust forecasters by looking at their past predictions on unseen events.
- **Best Used For:** Complementary models and enough labeled rows for inner cross-validation, such as combining linear and tree classifiers.

### 2. How It Works (Intuition & Algorithm)

1. Reserve a final test set. Split the training rows into inner folds.
2. For each fold fit each base pipeline on the other folds and predict that fold.
3. Train a combiner on the assembled predictions. Refit base learners on all training rows for deployment.

### 3. Visual / Diagram

```text
inner train -> linear --+
            -> forest --+-> held-out scores Z -> combiner
new x -> refitted bases -> new scores Z* -> same combiner
```

![Models trained on B and C predict A. The other two folds rotate in the same way, filling a table of predictions for the combiner.](../diagrams/31_stacking.svg)

*Each row in the combiner’s training table comes from base models that did not see that row. The fitted stack still needs separate evaluation data.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. The subscript $*$ distinguishes predictions on new inputs from out-of-fold predictions on training rows.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $Z,\ Z_*$ | $n\times m,\ q\times m$ | Out-of-fold base probabilities for $n$ training examples and refitted base probabilities for $q$ new rows, from $m$ models. |
| $k(i),\ f_j^{(-k(i))}$ | $1,\ \text{function}$ | Fold containing row $i$ and base model $j$ trained without that fold. |
| $a,\ b$ | $m\times1,\ 1$ | Learned weights on the base predictions and combiner intercept. |
| $p,\ y$ | $n\times1$ | Combined probabilities and observed binary labels. $\sigma(u)=1/(1+e^{-u})$ maps log odds to probability. |
| $L,\ \lambda,\ \eta$ | $1$ | Average log loss, optional squared-weight penalty strength and gradient step size. |

**Model / Hypothesis Equation (Normal Form):** $\hat p(x)=\sigma(b+\sum_j a_j f_j(x))$, with logistic sigmoid $\sigma$, offset $b$ and base probabilities $f_j$.

**Loss / Objective Function:** Minimize binary log loss $L=-\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]/n$. L2 adds $\lambda\|a\|^2/2$ with penalty strength $\lambda$.

**How the equations follow**

Column $j$ of $Z$ is a new feature, but every entry must be computed on an excluded row. Otherwise a model that memorizes labels can appear to be a perfect predictor. The combiner score for row $i$ is $u_i=b+\sum_j a_jZ_{ij}$.

$$
\frac{\partial\ell_i}{\partial u_i}=\sigma(u_i)-y_i,\qquad \frac{\partial L}{\partial a_j}=\frac1n\sum_i Z_{ij}(p_i-y_i).\tag{1}
$$

The gradient compares each base probability with the errors still made by the combined model. Multiplying by $Z^\top$ accumulates these contributions. At inference the combiner parameters stay fixed while the refitted base models produce $Z_*$.

**Matrix form**

$$
Z_{ij}=f_j^{(-k(i))}(x_i),\quad p=\sigma(Za+b\mathbf1_n)\tag{2}
$$

$$
\nabla_a L=Z^\top(p-y)/n,\qquad p_*=\sigma(Z_*a+b\mathbf1_q)\tag{3}
$$

The combiner treats a column of predictions like any other feature. Its validity depends on how that column was generated. Fit the entire base pipeline, including the scaler, inside each inner training fold.

**Optimization / Update Rule:** Use $a\leftarrow a-\eta(\nabla_a L+\lambda a)$ for step size $\eta$ and update $b$ by subtracting $\eta$ times the mean probability error. At inference $q$ new rows use the refitted base models.

**Worked example**

$$
Z=\begin{bmatrix}0.2&0.4\\0.7&0.9\end{bmatrix},\quad y=\begin{bmatrix}0\\1\end{bmatrix},\quad a=0,\ b=0\tag{4}
$$

$$
\nabla_a L=\tfrac12\begin{bmatrix}0.2&0.7\\0.4&0.9\end{bmatrix}\begin{bmatrix}0.5\\-0.5\end{bmatrix}=\begin{bmatrix}-0.125\\-0.125\end{bmatrix}\tag{5}
$$

Both base probabilities are higher on the positive row. With $a=(0,0)^\top$ and $\eta=1$, a first step gives $a=(0.125,0.125)^\top$. To construct $Z_*$ for $q$ future rows, refit each base pipeline on all available training rows, keeping the learned combiner fixed.

**Trace one matrix entry**

![One combiner update before averaging. Zᵀ (2 by 2) times Errors (2 by 1) gives Gradient sum (2 by 1). Row 2, column 1 gives −1/4.](../diagrams/matrix/31_stacking.svg)

Both entries are −1/4. Averaging over two examples gives a gradient of −1/8 for each slope.

**Key Assumptions:** Inner splits must reflect deployment and prevent group leakage. Base predictions should add different information.

#### Further analysis

**How does leakage appear in a prediction matrix?**

For a fixed linear smoother, show why an out-of-fold prediction cannot use the row's own target. Test whether a zero diagonal alone rules out leakage from another row in the same fold.

<details>
<summary>Worked argument</summary>

Use folds $\{1,2\}$ and $\{3,4\}$ and a learner returning the training mean. The out-of-fold column $z=Hy$ is generated by

$$
H=\tfrac12\begin{bmatrix}0&0&1&1\\0&0&1&1\\1&1&0&0\\1&1&0&0\end{bmatrix}.\tag{6}
$$

Every block mapping a fold's labels to its own rows is zero. A zero diagonal alone would still allow row 1 to use row 2. For an honest fold, all training operations including label-based feature selection must exclude both held-out rows.

</details>

[Full lecture and related problem](../lectures/31_stacking.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| cv | Inner folds | Smaller inner fits | High retraining cost |
| Combiner C | Inverse penalty | Weak combination | Unstable weights |

**Strengths (Pros):**

- Learns how to combine models
- Uses out-of-fold evidence

**Weaknesses (Cons):**

- Repeated fits
- Sensitive to leakage

**Time & Space Complexity:** For $F$ folds and base fit times $T_j$, budget roughly $(F+1)\sum_jT_j$ plus combiner fitting. Store $O(nm)$ scores plus fitted models. A query takes all base prediction times plus $O(m)$ time and space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Keep imputation, categorical encoding and scaling inside the base pipelines that need them. Only the linear learner here needs scaling.

**Sanity Check:** Compare the stack with its best base model on untouched rows. Each training entry in Z must come from a model that excluded its row.

**Before the experiment.** Can a one-neighbor model get every training label right while getting every leave-one-out label wrong?

**Practice:** [Open the Colab notebook](../notebooks/31_stacking.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Training the combiner on in-sample base predictions can reward memorization.
- **Related Topics:** [Voting Classifiers](32_voting.md) · [Bagging (Bootstrap Aggregating)](29_bagging.md) · [Logistic Regression](05_logistic_regression.md)

#### Problems

1. Why is an outer validation split needed if every row in $Z$ was held out?
2. For a fixed linear smoother, show why an out-of-fold prediction cannot use the row's own target. Test whether a zero diagonal alone rules out leakage from another row in the same fold.
3. Construct the two-fold mean-prediction operator for four rows. Perturb one label and identify exactly which meta-features change.

<details>
<summary>Check your reasoning</summary>

Each row was held out from the base models, but its label trained the combiner. Only an outer split evaluates the entire stack on unseen examples.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/31_stacking.ipynb)

# 03.1e · Logistic Regression

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/05_logistic_regression.md) · [Worked matrix example](../lectures/05_logistic_regression.md#worked-matrix-example) · [Colab notebook](../notebooks/05_logistic_regression.ipynb)

### 1. The Big Picture (What & Why)

**How does a linear score become a probability of a late delivery?**

- **What is it?** Logistic regression predicts the chance of a yes-or-no outcome. It turns a weighted sum into a number between zero and one.
- **Why do we use it?** A line fitted directly to binary labels can predict below zero or above one. The sigmoid bounds each estimate.
- **Real-World Analogy:** An adjustable alarm converts a risk reading into a yes or no decision.
- **Best Used For:** Binary labels on numeric or encoded tables, such as whether a shipment will miss its deadline.

### 2. How It Works (Intuition & Algorithm)

1. Encode the event as one and score each row.
2. Turn scores into probabilities, then compare them with observed labels.
3. Update weights to reduce log loss. Choose a threshold using validation costs.

### 3. Visual / Diagram

```text
features -> score z -> sigmoid -> probability -> decision
             0           |            0.50      cutoff 0.5
             2           |            0.88      positive
```

![A sigmoid rises from near zero to near one. A score of zero gives probability 0.5, and a score of 1.25 gives approximately 0.777.](../diagrams/05_logistic_regression.svg)

*The single-observation update moves the score from 0 to 1.25. The probability increases by about 28 percentage points.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $n$ counts examples and $d$ counts columns including the intercept. The subscript “slopes” excludes that intercept from the penalty.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ x_i,\ w$ | $n\times d,\ d\times1,\ d\times1$ | Inputs, one row written vertically and one weight per column. A column of ones carries the intercept. |
| $y_i,\ p_i$ | $1$ | Observed label in $\{0,1\}$ and estimated probability of label 1. |
| $z_i,\ \sigma$ | $1,\ \mathbb R\to(0,1)$ | Linear score, interpreted as log odds, and sigmoid function converting it to a probability. |
| $L,\ \nabla L,\ \eta$ | $1,\ d\times1,\ 1$ | Average log loss, its weight derivatives and the step size. |
| $C,\ \lambda$ | $1$ | Inverse regularization setting and corresponding L2 penalty on slopes only. |

**Model / Hypothesis Equation (Normal Form):** $P(y_i=1\mid x_i)=\sigma(x_i^\top w)$, where $w$ includes the intercept.

**Loss / Objective Function:** $L=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$. Add $\lambda\|w_{\rm slopes}\|^2/2$ for L2 regularization, with $\lambda=1/(nC)$ for unit weights.

**How the equations follow**

A straight line can represent any log odds, $\log[p_i/(1-p_i)]=z_i$. Exponentiating and solving for $p_i$ gives the sigmoid. The probability assigned to the observed label is $p_i^{y_i}(1-p_i)^{1-y_i}$.

Take its negative logarithm. Substitution of the sigmoid gives a convenient loss for row $i$.

$$
\ell_i=\log(1+e^{z_i})-y_i z_i,\qquad \frac{\partial \ell_i}{\partial z_i}=p_i-y_i.\tag{1}
$$

Since $\partial z_i/\partial w=x_i$, multiply the probability error by the input and average across the batch. For a positive label with $p_i=0.2$, the score derivative is $-0.8$, so gradient descent pushes the score up.

**Matrix form**

$$
z=Xw,\quad p=\sigma(z),\quad \sigma(t)=1/(1+e^{-t})\tag{2}
$$

$$
\nabla L=\tfrac1n X^\top(p-y),\quad w_{\rm new}=w-\eta\nabla L\tag{3}
$$

**Optimization / Update Rule:** Use the gradient above with step size $\eta>0$. For L2, add $\lambda w_{\rm slopes}$ to the slope gradient. The notebook’s quick fit uses L-BFGS.

**Worked example**

$$
X=\begin{bmatrix}1&2\\1&-1\end{bmatrix},\quad y=\begin{bmatrix}1\\0\end{bmatrix},\quad w=\begin{bmatrix}0\\0\end{bmatrix}\tag{4}
$$

$$
\nabla L=\tfrac12\begin{bmatrix}1&1\\2&-1\end{bmatrix}\begin{bmatrix}-0.5\\0.5\end{bmatrix}=\begin{bmatrix}0\\-0.75\end{bmatrix}\tag{5}
$$

Both starting probabilities are 0.5. Opposite errors cancel in the intercept but reinforce each other in the slope. At step size 0.5 the new weights are $(0,0.375)^\top$. The opening diagram uses just the first observation, so its gradient has no contribution from the second row.

**Trace one matrix entry**

![How two errors combine. Xᵀ (2 by 2) times p − y (2 by 1) gives Summed gradient (2 by 1). Row 2, column 1 gives −3/2.](../diagrams/matrix/05_logistic_regression.svg)

The slope contributions reinforce each other. Divide by the batch size to obtain the mean gradient −0.75.

**Key Assumptions:** Log odds should be roughly linear in the chosen features. Perfect separation can prevent a finite unpenalized solution.

#### Further analysis

**Why might perfect classification have no finite maximum likelihood estimate?**

Place examples at minus one and plus one with labels zero and one. With no intercept, decide whether a finite coefficient minimizes logistic loss. Explain what a positive quadratic penalty changes.

<details>
<summary>Worked argument</summary>

For slope $w$ both examples assign probability $\sigma(w)$ to their correct label, where $\sigma(t)=1/(1+e^{-t})$. Their summed loss and derivative are

$$
J(w)=2\log(1+e^{-w}),\qquad J'(w)=-\frac{2}{1+e^w}.\tag{6}
$$

Every positive slope classifies both correctly. Yet the derivative remains negative at every finite slope. The loss approaches zero as $w$ grows and never reaches it. A tiny gradient can therefore coexist with a coefficient that keeps growing.

Adding $\lambda w^2/2$ changes the derivative to $J'(w)+\lambda w$. For $\lambda>0$ it is strictly increasing, negative at zero and eventually positive. Its unique root is a finite minimum.

</details>

[Full lecture and related problem](../lectures/05_logistic_regression.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| C | Inverse penalty | Near-constant predictions | Extreme scores |
| Decision threshold | Positive cutoff | Many false alarms | Many missed events |

**Strengths (Pros):**

- Estimates probabilities
- Coefficients describe log odds

**Weaknesses (Cons):**

- Linear boundary
- Sensitive to unmodeled interactions

**Time & Space Complexity:** $T$ gradient passes cost $O(Tnd)$ time and $O(n+d)$ extra space. Predict in $O(d)$ time with $O(d)$ weights.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Check held-out log loss against a constant training prevalence and plot observed frequency by predicted risk bin.

**Before the experiment.** Compare one gradient update for a late and an on-time trip at the same score. Which prediction needs the larger correction at score 4?

**Practice:** [Open the Colab notebook](../notebooks/05_logistic_regression.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Holding other features fixed, increasing feature $j$ by one unit multiplies the odds by $e^{w_j}$. The probability change depends on the starting odds.
- **Related Topics:** [Softmax Regression](06_softmax_regression.md) · [IRLS (Iteratively Reweighted Least Squares)](10_irls.md) · [Support Vector Machines (SVM)](19_svm.md)

#### Problems

1. Does changing the decision threshold change the fitted probabilities?
2. Place examples at minus one and plus one with labels zero and one. With no intercept, decide whether a finite coefficient minimizes logistic loss. Explain what a positive quadratic penalty changes.
3. Evaluate loss and derivative at increasing slopes using stable logarithms. Locate a sign change of the penalized derivative.

<details>
<summary>Check your reasoning</summary>

No. It changes which probabilities trigger a positive decision. The likelihood and fitted weights stay fixed.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/05_logistic_regression.ipynb)

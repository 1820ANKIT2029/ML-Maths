# 03.7a · Perceptron

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/40_perceptron.md) · [Worked matrix example](../lectures/40_perceptron.md#worked-matrix-example) · [Colab notebook](../notebooks/40_perceptron.ipynb)

### 1. The Big Picture (What & Why)

**How does a single mistake rotate a linear decision boundary?**

- **What is it?** A perceptron makes a yes-or-no decision using a weighted sum. It changes its weights when it makes a mistake or lands exactly on the boundary.
- **Why do we use it?** A batch solver can be inconvenient for a stream of labeled examples. A perceptron can correct its boundary immediately after one mistake.
- **Real-World Analogy:** Move a divider a little whenever an item lands on the wrong side.
- **Best Used For:** Fast online binary classification of approximately separable data, such as sparse text vectors.

### 2. How It Works (Intuition & Algorithm)

1. Initialize weights and an intercept.
2. Score each row and check its signed margin. On a mistake or tie move toward the correct side.
3. Repeat for a pass budget and predict by the sign of the new score.

### 3. Visual / Diagram

```text
x -> w'x + b -> sign -> compare to label y
                     correct: keep weights
                     mistake: add eta*y*x to w
```

![A positive example at 2 and a negative one at 0 are shown. Before the second update the boundary is at −0.5. After the second update it is at 0, so the negative example is now a tie.](../diagrams/40_perceptron.svg)

*The score changes from 1 + 2x to 2x. A correction improves the signed score of the mistaken row, but it can take more updates to classify it strictly.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. There are $d$ measured features. Adding the intercept creates a parameter vector with $d+1$ entries.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ A$ | $n\times d,\ n\times(d+1)$ | $n$ feature rows and the same rows with a leading 1, so $A=[\mathbf1_n,X]$. |
| $w,\ b,\ \theta$ | $d\times1,\ 1,\ (d+1)\times1$ | Slopes, intercept and stacked parameters $\theta=(b,w^\top)^\top$. |
| $y,\ m$ | $n\times1$ | Signed labels $y_i\in\{-1,1\}$ and signed scores. A mistake or tie has $m_i\le0$. |
| $\eta,\ A_{i:}$ | $1,\ 1\times(d+1)$ | Positive step size and augmented row used for a correction. |

**Model / Hypothesis Equation (Normal Form):** $\hat y_i=\operatorname{sign}(w^\top x_i+b)$ where $w$ is normal to the boundary and $b$ is the intercept. Use a fixed tie rule.

**Loss / Objective Function:** The perceptron criterion sums $\max(0,-m_i)$ for signed margins $m_i$. At zero the standard algorithm takes a correcting subgradient even though the loss is zero.

**How the equations follow**

For the augmented column $a_i=A_{i:}^\top$, the signed score is $m_i=y_i a_i^\top\theta$. For $m_i<0$ the loss is $-m_i$ and its gradient is $-y_i a_i$. At a tie, the two active linear pieces have gradients $0$ and $-y_i a_i$. Their convex combinations are subgradients. Choosing $-y_i a_i$ gives the stated update even at $m_i=0$.

$$
\Delta m_j=y_j a_j^\top(\eta y_i a_i)=\eta y_i y_j a_j^\top a_i.\tag{1}
$$

This explains what happens to every other row $j$. For $j=i$, the change is positive because $y_i^2=1$. For another row it can be negative. The matrix of all such interactions is $\operatorname{diag}(y)AA^\top\operatorname{diag}(y)$, where $\operatorname{diag}(y)$ puts the labels on the diagonal.

**Matrix form**

$$
m=\operatorname{diag}(y)A\theta,\qquad \theta_{\rm new}=\theta+\eta y_i A_{i:}^\top\quad\text{when }m_i\le0\tag{2}
$$

The intercept is the weight on the leading 1. Updating that coordinate by $\eta y_i$ moves the boundary, while updating the remaining coordinates can change its orientation.

**Optimization / Update Rule:** Apply the displayed update with positive step $\eta$. For a violated example its own signed score rises by $\eta(\|x_i\|^2+1)$.

**Worked example**

$$
A=\begin{bmatrix}1&2\\1&0\end{bmatrix},\quad y=\begin{bmatrix}1\\-1\end{bmatrix},\quad\theta_0=\begin{bmatrix}0\\0\end{bmatrix},\quad\eta=1\tag{3}
$$

$$
\theta_1=\begin{bmatrix}1\\2\end{bmatrix},\qquad \theta_2=\begin{bmatrix}1\\2\end{bmatrix}-\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}0\\2\end{bmatrix}\tag{4}
$$

The first tie triggers a positive update. The second row now scores 1, giving signed score −1. After its update the full signed-score vector is $(4,0)^\top$. The second observation still lies on the boundary.

**Trace one matrix entry**

![Cross-effects of the two perceptron updates. Signed Gram matrix (2 by 2) times Update counts (2 by 1) gives Signed margins (2 by 1). Row 2, column 1 gives 0.](../diagrams/matrix/40_perceptron.svg)

The second example’s own gain of 1 cancels the −1 caused by the first update. A zero margin is a tie.

**Key Assumptions:** The finite-mistake guarantee requires separability with a positive margin and bounded inputs. Overlapping labels require a stopping rule.

#### Further analysis

**How many mistakes can the perceptron make on separable data?**

Assume bounded input length and a positive separating margin. Prove a finite mistake bound by comparing progress along a separator with growth of the weight norm.

<details>
<summary>Worked argument</summary>

Let $\|x_i\|\le R$ and assume a unit vector $u$ satisfies $y_i u^\top x_i\ge\gamma>0$ with labels $\pm1$. Start at zero. When $y_iw^\top x_i\le0$, update $w'=w+y_ix_i$. Each update increases $u^\top w$ by at least $\gamma$, while

$$
\|w'\|^2=\|w\|^2+2y_iw^\top x_i+\|x_i\|^2\le\|w\|^2+R^2.\tag{5}
$$

After $M$ mistakes, $M\gamma\le u^\top w_M\le\|w_M\|\le R\sqrt M$ by Cauchy–Schwarz. Therefore $M\le(R/\gamma)^2$. A bias can be included by augmenting the examples and recomputing both constants. With no positive margin the proof supplies no stopping guarantee.

</details>

[Full lecture and related problem](../lectures/40_perceptron.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| max_iter | Epoch budget | Stops before separation | Continues cycling on noise |
| tol | Stopping tolerance | Longer training | May stop too early |

**Strengths (Pros):**

- Online updates
- Small memory footprint

**Weaknesses (Cons):**

- No probability estimates
- Can cycle on noisy labels

**Time & Space Complexity:** $T$ epochs cost $O(Tnd)$ time with $O(d)$ parameter storage. A prediction costs $O(d)$ time and constant extra space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot mistakes per epoch. On a separable toy problem they should reach zero. Compare different row orders on overlapping data.

**Before the experiment.** Train on the same features twice. What changes when a duplicate input receives the opposite label?

**Practice:** [Open the Colab notebook](../notebooks/40_perceptron.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Zero training mistakes do not imply a maximum-margin solution.
- **Related Topics:** [Support Vector Machines (SVM)](19_svm.md) · [Logistic Regression](05_logistic_regression.md) · [Multi-layer Perceptron (MLP)](41_mlp.md)

#### Problems

1. Does a correction guarantee that the updated row is now strictly correct?
2. Assume bounded input length and a positive separating margin. Prove a finite mistake bound by comparing progress along a separator with growth of the weight norm.
3. Train on four separable examples from zero weights. Record each mistaken update and check both inequalities and the final bound.

<details>
<summary>Check your reasoning</summary>

No. Its signed score increases by $\eta\|A_{i:}\|^2$, but that may only bring it to zero or leave it negative. Other rows can also change sign.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/40_perceptron.ipynb)

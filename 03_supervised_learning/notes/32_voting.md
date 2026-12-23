# 03.6e · Voting Classifiers

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/32_voting.md) · [Worked matrix example](../lectures/32_voting.md#worked-matrix-example) · [Colab notebook](../notebooks/32_voting.ipynb)

### 1. The Big Picture (What & Why)

**How can two of three classifiers vote yes while their average probability says no?**

- **What is it?** Voting combines several classifiers using fixed weights. Hard voting counts their chosen labels, while soft voting averages their estimated probabilities.
- **Why do we use it?** A single classifier may be unreliable in one region. Fixed voting combines different classifiers without estimating a second model.
- **Real-World Analogy:** A committee can count first choices or average each member's confidence scores.
- **Best Used For:** Classification with complementary estimators and limited data for training a combiner.

### 2. How It Works (Intuition & Algorithm)

1. Fit each classifier separately on training data.
2. Align class columns and collect predicted labels or probabilities.
3. Normalize nonnegative voting weights, add votes and select the largest total.

### 3. Visual / Diagram

```text
P(A):  0.51  0.52  0.01
hard:    A     A     B   -> A wins 2 to 1
soft: mean P(A) = 0.347  -> B wins
```

![Three probabilities 0.51, 0.52 and 0.01 yield two positive votes but a mean probability of 0.347, below the threshold of 0.5.](../diagrams/32_voting.svg)

*The third model is much more confident. Hard voting gives it one vote, while averaging preserves the size of its probability estimate.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $P,\ H$ | $B\times K$ | For one input, the $B$ probability vectors over $K$ classes and the one-hot winners of the same models. |
| $w$ | $B\times1$ | Nonnegative model weights normalized to sum to one. Equal voting uses $w_b=1/B$. |
| $h_b(x),\ \hat c$ | $1$ | Winning label of model $b$ and winning ensemble label. Use a consistent rule to break ties. |
| $p_{\rm soft},\ p_{\rm hard}$ | $K\times1$ | Weighted mean probabilities and weighted fractions of hard votes for each class. |

**Model / Hypothesis Equation (Normal Form):** $\hat c(x)=\arg\max_c\sum_b w_b p_{bc}(x)$ for soft votes, using normalized weights $w_b$ and model probabilities $p_{bc}$.

**Loss / Objective Function:** Each base model has its own loss. Hard voting minimizes weighted disagreement $\sum_b w_b\mathbf1[c\ne h_b(x)]$ with the predicted labels $h_b(x)$.

**How the equations follow**

For candidate class $c$, set $H_{bc}=\mathbf1[h_b(x)=c]$. The vote for $c$ is the sum of weights of models agreeing with it. The remainder measures disagreement.

$$
\sum_b w_b\mathbf1[h_b(x)\ne c]=1-\sum_b w_b H_{bc}.\tag{1}
$$

Minimizing disagreement therefore selects the largest component of $H^\top w$. For soft voting keep the actual probabilities $P_{bc}$ instead of rounding each row to its winner. The resulting vector sums to one because the rows and the weights each sum to one.

**Matrix form**

$$
p_{\rm soft}=P^\top w,\qquad p_{\rm hard}=H^\top w,\qquad \hat c=\arg\max_c p_c\tag{2}
$$

Each class receives one weighted sum across models. Replacing a probability row with a one-hot winner before averaging can change the decision, even with identical weights.

**Optimization / Update Rule:** Fit base models independently. Choose voting type and relative weights on validation folds, then freeze them. Soft voting averages distributions before taking a maximum.

**Worked example**

$$
P=\begin{bmatrix}0.49&0.51\\0.48&0.52\\0.99&0.01\end{bmatrix},\quad H=\begin{bmatrix}0&1\\0&1\\1&0\end{bmatrix},\quad w=\tfrac13\mathbf1_3\tag{3}
$$

$$
P^\top w=\tfrac13\begin{bmatrix}1.96\\1.04\end{bmatrix},\qquad H^\top w=\tfrac13\begin{bmatrix}1\\2\end{bmatrix}\tag{4}
$$

With columns ordered as classes 0 and 1, soft voting selects 0 and hard voting selects 1. The third classifier assigns just 0.01 probability to class 1. The hard rule discards the magnitude of that disagreement.

**Trace one matrix entry**

![Preserve confidence until after aggregation. Class rows Pᵀ (2 by 3) times Equal weights (3 by 1) gives Soft vote (2 by 1). Row 2, column 1 gives 26/75.](../diagrams/matrix/32_voting.svg)

The exact positive share is 26/75, about 0.347. Thresholding each model first would give a positive share of 2/3.

**Key Assumptions:** Class labels must align. Soft voting benefits from comparable calibration and partly independent errors.

#### Further analysis

**When does adding a second voter reduce squared probability error?**

For binary labels, decompose the average Brier loss of two voters into the loss of their mean prediction and a disagreement term.

<details>
<summary>Worked argument</summary>

For label $y\in\{0,1\}$, probabilities $p,q$ and their mean $m=(p+q)/2$, expand both errors around $m$. The cross terms sum to zero.

$$
\tfrac12[(p-y)^2+(q-y)^2]=(m-y)^2+\tfrac14(p-q)^2.\tag{5}
$$

The mean prediction cannot have greater Brier loss than the average voter. It can be worse than the stronger voter. Disagreement pays off only relative to a baseline that already includes the weaker model.

</details>

[Full lecture and related problem](../lectures/32_voting.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Relative weight | Influence of one learner | Useful signal ignored | One model dominates |
| Voter count | Number of opinions | Little diversity | Redundant work and votes |

**Strengths (Pros):**

- Simple combination
- Parallel fitting

**Weaknesses (Cons):**

- Fixed trust across inputs
- Extreme probabilities can dominate

**Time & Space Complexity:** Training time and model space sum over base fits. Inference adds $O(BK)$ time to base predictions and $O(K)$ streaming space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Keep imputation, categorical encoding and scaling inside the base pipelines that need them. Only the linear learner here needs scaling.

**Sanity Check:** Compare hard and soft votes on identical folds. Check whether one overconfident model frequently overrides the others.

**Before the experiment.** Give the third model a weight between zero and one. Which rule changes its prediction first?

**Practice:** [Open the Colab notebook](../notebooks/32_voting.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Averaging numeric class IDs treats arbitrary label codes as ordered measurements.
- **Related Topics:** [Stacking (Stacked Generalization)](31_stacking.md) · [Bagging (Bootstrap Aggregating)](29_bagging.md) · [Random Forests](28_random_forests.md)

#### Problems

1. What must agree across models before you average probability columns?
2. For binary labels, decompose the average Brier loss of two voters into the loss of their mean prediction and a disagreement term.
3. Calculate all three quantities on a short validation sample. Check the equality and determine whether the ensemble beats the best individual.

<details>
<summary>Check your reasoning</summary>

The class order. After alignment, also inspect calibration. A poorly calibrated model can dominate the soft decision through extreme probabilities.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/32_voting.ipynb)

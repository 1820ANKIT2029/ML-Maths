# 03.6j · AdaBoost

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/37_adaboost.md) · [Worked matrix example](../lectures/37_adaboost.md#worked-matrix-example) · [Colab notebook](../notebooks/37_adaboost.ipynb)

### 1. The Big Picture (What & Why)

**Why does the next stump pay more attention to a mistake?**

- **What is it?** AdaBoost trains a sequence of simple classifiers. Each new one pays more attention to previous mistakes, and stronger classifiers get a larger vote.
- **Why do we use it?** An equal vote gives every learner the same influence. AdaBoost emphasizes difficult observations and gives better rules more say.
- **Real-World Analogy:** A tutor gives extra practice on yesterday's missed questions and trusts accurate tutors more.
- **Best Used For:** Binary or multiclass tabular classification with simple weak rules and relatively reliable labels.

### 2. How It Works (Intuition & Algorithm)

1. Give each training row equal weight.
2. Fit a weak classifier and measure its weighted error.
3. Increase the relative weights of mistakes, normalize and repeat. Predict from the weighted vote.

### 3. Visual / Diagram

```text
four rows:  1/4   1/4   1/4   1/4
result:      ok    ok    ok   wrong
next:       1/6   1/6   1/6   1/2
```

![Four equally weighted cases start at 25% each. After the fourth is misclassified it gets 50% and each correct case gets one sixth.](../diagrams/37_adaboost.svg)

*The mistaken row now carries the same training weight as all three correct rows combined. The next stump has a strong incentive to correct it.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. There are $T$ boosting rounds. The observation weights $D_t$ sum to one and the vote weights $\alpha_t$ need not.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $H,\ h_t$ | $n\times T,\ n\times1$ | Signed predictions on $n$ examples for $T$ learners and the column for round $t$. |
| $D_t,\ y,\ m_t$ | $n\times1$ | Normalized observation weights, true labels in $\{-1,1\}$ and correctness signs $m_t=y\odot h_t$. |
| $e_t,\ \alpha_t$ | $1$ | Total weight of mistakes and the new learner's vote size. Stack the vote sizes in $\alpha$. |
| $u,\ \mathbf1_n$ | $n\times1$ | Unnormalized next weights and the ones vector used to sum them. $\odot$ multiplies corresponding entries. |

**Model / Hypothesis Equation (Normal Form):** $\hat y(x)=\operatorname{sign}\sum_t\alpha_t h_t(x)$ with signed weak predictions $h_t$ and vote weights $\alpha_t$.

**Loss / Objective Function:** Minimize exponential loss $\sum_i e^{-y_i F(x_i)}$, where $F$ is the running signed vote before thresholding. Incorrect high-confidence decisions cost exponentially more.

**How the equations follow**

For a trial vote $a$, adding $a h_t$ changes exponential loss by a factor $e^{-a}$ on correct examples and $e^a$ on mistakes. The total correct weight is $1-e_t$.

$$
J(a)=(1-e_t)e^{-a}+e_t e^a,\qquad J'(a)=0\Rightarrow e^{2a}=(1-e_t)/e_t.\tag{1}
$$

Taking half the log gives the vote weight for $0<e_t<1/2$. For an error of one quarter, a mistake receives three times the relative multiplier of a correct prediction. Renormalization keeps the row weights summing to one.

**Matrix form**

$$
m_t=y\odot h_t,\quad e_t=D_t^\top\mathbf1[m_t<0],\quad \alpha_t=\tfrac12\log\frac{1-e_t}{e_t}\tag{2}
$$

$$
u=D_t\odot\exp(-\alpha_t m_t),\quad D_{t+1}=\frac{u}{\mathbf1_n^\top u},\qquad \hat y=\operatorname{sign}(H\alpha)\tag{3}
$$

A correct row has $m_i=1$ and a mistaken row has $m_i=-1$. Their exponential factors differ by a ratio of $\exp(2\alpha_t)$. Normalize only after applying both factors.

**Optimization / Update Rule:** The displayed step minimizes loss along the new rule. Here $e_t$ is weighted error and $\odot$ multiplies entries in matching positions. Stop or handle perfect rules separately. The notebook’s quick fit uses a learning rate of 0.6 instead of the diagram’s full step of 1 and scikit-learn's discrete multiclass vote convention.

**Worked example**

$$
D_1=\tfrac14\mathbf1_4,\quad m_1=\begin{bmatrix}1\\1\\1\\-1\end{bmatrix},\quad e_1=1/4,\quad \alpha_1=\tfrac12\log 3\tag{4}
$$

$$
D_2=\tfrac16\begin{bmatrix}1\\1\\1\\3\end{bmatrix}\tag{5}
$$

The wrong row has three times the weight of each correct row after the update. The four weights sum to one. A new learner that fixes the last row while missing two of the first three has weighted error $1/3$.

**Trace one matrix entry**

![Which learner should receive the next vote? Mistake masks (2 by 4) times Updated weights (4 by 1) gives Weighted errors (2 by 1). Row 2, column 1 gives 1/3.](../diagrams/matrix/37_adaboost.svg)

The second learner misses two lighter rows. Their combined weight is 1/3, below the current stump’s 1/2.

**Key Assumptions:** Each binary weak rule needs weighted error below one half for a positive vote. Persistent label errors can dominate later fits.

#### Further analysis

**Why should a nearly random stump receive so little weight?**

Express the exponential loss reduction in terms of the edge over chance. Compare errors of .49 and .25.

<details>
<summary>Worked argument</summary>

Let $\epsilon$ be weighted error and $\delta=1/2-\epsilon$ the improvement over chance. For coefficient $a$ the multiplicative loss factor is $Z(a)=(1-\epsilon)e^{-a}+\epsilon e^a$. Equating its derivative to zero gives $a^*=\tfrac12\log((1-\epsilon)/\epsilon)$.

$$
Z(a^*)=2\sqrt{\epsilon(1-\epsilon)}=\sqrt{1-4\delta^2}\approx1-2\delta^2.\tag{6}
$$

For $0<\epsilon<1$ the curvature $Z''(a)=Z(a)>0$ proves that the stationary point is the unique minimum. At zero error $Z(a)=e^{-a}$ has no finite minimizer and the perfect learner can end training. The last approximation uses a first-order expansion of the square root near one. At error .49 the loss decreases by about .02 percent. At .25 it decreases by about 13.4 percent. These figures describe one round of training under the current weights.

</details>

[Full lecture and related problem](../lectures/37_adaboost.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| learning_rate | Vote shrinkage | Slow corrections | Concentrates on errors |
| n_estimators | Weak learner count | Simple boundary | Chases noisy points |

**Strengths (Pros):**

- Combines simple rules
- Focuses on hard examples

**Weaknesses (Cons):**

- Sensitive to mislabeled rows
- Sequential fitting

**Time & Space Complexity:** For $T$ stumps and $d$ features, repeated sorting costs $O(Tdn\log n)$ time with $O(n+T)$ extra space for weights, indices and stumps. Binary scoring needs $O(T)$ time and constant scratch.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Plot staged validation accuracy. Check whether a handful of rows are wrong at every stage.

**Before the experiment.** Compare two candidate stumps after the first weight update. Could the one making more mistakes win?

**Practice:** [Open the Colab notebook](../notebooks/37_adaboost.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** The weighted error uses the current row weights. Counting mistakes equally after round one gives the wrong vote size.
- **Related Topics:** [Gradient Boosting Machines (GBM)](33_gradient_boosting.md) · [Voting Classifiers](32_voting.md) · [Random Forests](28_random_forests.md)

#### Problems

1. Why stop or reconsider a candidate at weighted error 0.5?
2. Express the exponential loss reduction in terms of the edge over chance. Compare errors of .49 and .25.
3. Compute the optimal coefficient and normalization factor for each error. Check their relationship with the edge.

<details>
<summary>Check your reasoning</summary>

Its vote coefficient is zero, so it changes neither the ensemble score nor the training weights. At zero error the logarithm diverges, so handle a perfect learner separately.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/37_adaboost.ipynb)

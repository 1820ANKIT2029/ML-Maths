# 03.6f · Gradient Boosting Machines (GBM)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/33_gradient_boosting.md) · [Worked matrix example](../lectures/33_gradient_boosting.md#worked-matrix-example) · [Colab notebook](../notebooks/33_gradient_boosting.ipynb)

### 1. The Big Picture (What & Why)

**What exactly does the next tree learn from the mistakes of the last one?**

- **What is it?** Gradient boosting builds a predictor one small correction at a time. Each new tree tries to reduce the errors left by earlier trees.
- **Why do we use it?** A shallow tree may leave systematic errors. Later trees learn corrections targeted at the current ensemble.
- **Real-World Analogy:** An editor makes a first draft, then fixes the largest remaining errors in successive passes.
- **Best Used For:** Nonlinear regression or classification on medium-sized tables, such as demand forecasting from known inputs.

### 2. How It Works (Intuition & Algorithm)

1. Initialize a constant prediction minimizing the loss.
2. Compute the negative loss gradient for each row and fit a shallow regression tree to it.
3. Scale the correction, add it and repeat. Sum the trees for new inputs.

### 3. Visual / Diagram

```text
target 10, current 6 -> residual 4 -> tree predicts 3
step size 0.1 -> new prediction 6 + 0.1 * 3 = 6.3
```

![From an initial mean of 5, a stump suggests −3 for the first two rows and +3 for the last two. A half step changes predictions to 3.5 and 6.5.](../diagrams/33_gradient_boosting.svg)

*Follow one row across the figure. The stump averages the two residuals in its leaf, and only half of that correction enters the new prediction.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $F_t,\ h_t$ | $\text{functions}$ | Ensemble after round $t$ and the correction tree added at that round, with $T$ rounds in total. |
| $f,\ y,\ r$ | $n\times1$ | Current predictions, targets and desired correction $r_i=-\partial\ell(y_i,f_i)/\partial f_i$ on $n$ rows. |
| $Z,\ w$ | $n\times L,\ L\times1$ | One-hot routing into $L$ leaves and the constant correction in each leaf. |
| $\ell,\ \eta$ | $\text{function},\ 1$ | Loss on one observation and fraction of the fitted correction to add. |

**Model / Hypothesis Equation (Normal Form):** $F_T(x)=F_0+\eta\sum_{t=1}^T h_t(x)$ where $F_0$ is a baseline, $h_t$ is a correction tree and $\eta$ is the learning rate.

**Loss / Objective Function:** Minimize $\sum_i\ell(y_i,F(x_i))$. For $\ell(y,f)=(y-f)^2/2$ the first constant is the training mean. For binary log loss $\sigma$ maps a score to probability.

**How the equations follow**

For half squared loss, differentiating with respect to the current prediction gives $f_i-y_i$. Its negative points toward the target. For binary log loss the score passes through $\sigma(u)=1/(1+e^{-u})$, giving the probability error instead.

A tree must assign one correction to all observations in a leaf. For fixed routing the closest available correction in squared distance solves

$$
\min_w\frac12\|r-Zw\|^2\quad\Rightarrow\quad Z^\top(Zw-r)=0.\tag{1}
$$

The diagonal of $Z^\top Z$ counts each leaf's rows. The entries of $Z^\top r$ sum their requested corrections. Dividing gives the leaf averages. Multiplying by $\eta$ controls how far the ensemble moves before recomputing the errors.

**Matrix form**

$$
Z^\top Z w=Z^\top r,\quad f_{\rm new}=f+\eta Zw\tag{2}
$$

$$
r=y-f\ \text{for half squared loss},\qquad r=y-\sigma(f)\ \text{for binary log loss}\tag{3}
$$

**Optimization / Update Rule:** Fit leaf means to the negative gradients as shown for squared loss. For other losses one can refine the step in each leaf by minimizing that loss.

**Worked example**

$$
f=5\mathbf1_4,\quad r=\begin{bmatrix}-4\\-2\\2\\4\end{bmatrix},\quad Z=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}\tag{4}
$$

$$
2I_2w=\begin{bmatrix}-6\\6\end{bmatrix},\quad w=\begin{bmatrix}-3\\3\end{bmatrix},\quad f+0.5Zw=\begin{bmatrix}3.5\\3.5\\6.5\\6.5\end{bmatrix}\tag{5}
$$

For $y=(1,3,7,9)^\top$, squared error falls from 40 to 13. Recompute the gradient using these new predictions. With other losses, an additional line search or leaf optimization may refine the step.

**Trace one matrix entry**

![Find the corrections for the two leaves. Routing Zᵀ (2 by 4) times Residual r (4 by 1) gives Leaf totals (2 by 1). Row 1, column 1 gives −6.](../diagrams/matrix/33_gradient_boosting.svg)

The first two errors sum to −6. Divide by their count to get the stump value −3, then apply the learning rate.

**Key Assumptions:** Shallow trees should explain remaining signal. A validation curve is needed to distinguish signal from noise.

#### Further analysis

**When does a weak correction actually improve the loss?**

Given a residual vector and a candidate correction, derive the best scalar step for squared error. Determine the full interval of positive steps that help.

<details>
<summary>Worked argument</summary>

Let $r=y-F$ and let $h\ne0$ be the candidate vector of fitted corrections. Changing the prediction to $F+ah$ changes half-sum loss by

$$
J(a)-J(0)=-a\,r^\top h+\tfrac12a^2 h^\top h,\qquad a^*=\frac{r^\top h}{h^\top h}.\tag{6}
$$

Differentiate in $a$ to obtain $-r^\top h+a h^\top h$. The curvature $h^\top h>0$ gives a unique minimum with $(r-a^*h)^\top h=0$. Factoring the loss change as $(h^\top h)a(a-2a^*)/2$ shows that a positive step helps exactly when $0<a<2a^*$. If $r^\top h\le0$, no positive step helps. For $r=(3,1,-1)^\top$ and $h=(1,1,0)^\top$, the best step is $4/2=2$.

</details>

[Full lecture and related problem](../lectures/33_gradient_boosting.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| learning_rate | Step size | Needs more rounds | Overshoots |
| n_estimators | Number of rounds | Uncorrected errors | Fits noise |
| max_depth | Interaction depth | Too simple | High variance |

**Strengths (Pros):**

- Flexible loss choices
- Learns complex effects gradually

**Weaknesses (Cons):**

- Sequential training
- Coupled tuning choices

**Time & Space Complexity:** With per-tree fit time $A$, depth $D$ and at most $L$ leaves, train in $O(T(A+n))$ time and $O(TL+n)$ storage plus tree workspace. Score in $O(TD)$ time and constant extra space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Plot validation error after each round using staged predictions. Compare the best round with the last.

**Before the experiment.** Reuse the same two leaves for six rounds. Will the squared error reach zero?

**Practice:** [Open the Colab notebook](../notebooks/33_gradient_boosting.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Raw residuals give the correct correction for squared error. Other losses generally require different gradients.
- **Related Topics:** [XGBoost](34_xgboost.md) · [AdaBoost](37_adaboost.md) · [Histogram-based Gradient Boosting](38_histogram_boosting.md)

#### Problems

1. What is the best squared error achievable by repeatedly using just this partition?
2. Given a residual vector and a candidate correction, derive the best scalar step for squared error. Determine the full interval of positive steps that help.
3. Use residuals 3, 1 and minus 1 and a correction of 1, 1 and 0. Compare no step, the best step, and a step twice as large.

<details>
<summary>Check your reasoning</summary>

The two groups can converge to their respective means 2 and 8. Their within-group squared errors total 4. Further improvement requires distinguishing rows within at least one group.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/33_gradient_boosting.ipynb)

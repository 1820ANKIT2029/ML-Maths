# 03.6g · XGBoost

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/34_xgboost.md) · [Worked matrix example](../lectures/34_xgboost.md#worked-matrix-example) · [Colab notebook](../notebooks/34_xgboost.ipynb)

### 1. The Big Picture (What & Why)

**When is an extra split worth the cost of two leaf weights?**

- **What is it?** XGBoost builds trees in sequence and estimates how much each new split could improve the fit. It charges for extra leaves and large corrections.
- **Why do we use it?** A first derivative gives direction but little guidance about step size. Curvature and explicit leaf penalties help decide whether a split is worth adding.
- **Real-World Analogy:** Approve a new branch only when the expected savings cover both setup and operating costs.
- **Best Used For:** Structured regression and classification with nonlinear interactions, such as pricing from product attributes.

### 2. How It Works (Intuition & Algorithm)

1. Start from current predictions and compute first and second loss derivatives.
2. Aggregate their sums for each candidate child and compare penalized gains.
3. Grow valid splits, solve for leaf weights and add a shrunken tree.

### 3. Visual / Diagram

```text
rows -> gradients g and curvatures h
     -> group by leaf -> totals G,H -> weight -G/(H+lambda)
     -> shrink and add to current prediction
```

![Four gradients 2, 2, −2, −2 sum to zero. After splitting, each leaf has Hessian sum 2, gradient sum plus or minus 4 and an optimal update of minus or plus 1.](../diagrams/34_xgboost.svg)

*With weight penalty 2, each child improves the quadratic objective by 2. Subtract the split cost of 1 to obtain gain 3.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $j(x)$ identifies the leaf reached by input $x$ in the new tree. The subscript $t$ counts boosting rounds.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $f_i,\ g_i,\ h_i$ | $1$ | Current score and the first and second derivatives of the row loss with respect to that score. |
| $Z,\ w$ | $n\times L,\ L\times1$ | One-hot routing of $n$ examples to $L$ leaves and proposed corrections in those leaves. |
| $H,\ I_L$ | $n\times n,\ L\times L$ | Diagonal curvature matrix $H=\operatorname{diag}(h)$ and identity for the weight penalty. |
| $G_j,\ H_j$ | $1$ | Sums of gradients and curvatures over rows routed to leaf $j$. |
| $\lambda,\ \gamma,\ \eta$ | $1$ | Squared-weight penalty, cost per leaf and fraction of the correction actually applied. |

**Model / Hypothesis Equation (Normal Form):** $F_t(x)=F_{t-1}(x)+\eta w_{j(x)}$ with step $\eta$ and weight $w_{j(x)}$ from the new leaf containing $x$.

**Loss / Objective Function:** The quadratic approximation below adds $\lambda\|w\|^2/2+\gamma L$ to the loss change. Each new leaf incurs $\gamma$ and large scores incur an L2 cost.

**How the equations follow**

Approximate each row's loss change for an added score $u$ by $g_i u+h_i u^2/2$. Rows in one leaf share the same $u=w_j$, so their terms can be summed before minimizing.

$$
\tilde J_j=G_jw_j+\tfrac12(H_j+\lambda)w_j^2+\gamma,\quad\frac{\partial\tilde J_j}{\partial w_j}=G_j+(H_j+\lambda)w_j.\tag{1}
$$

A zero derivative gives $w_j=-G_j/(H_j+\lambda)$. Substitution gives minimum cost $\gamma-G_j^2/[2(H_j+\lambda)]$. Replacing a parent with two children pays for one additional leaf. This is why the gain subtracts $\gamma$ once.

**Matrix form**

$$
\tilde J(w)=g^\top Zw+\tfrac12w^\top(Z^\top HZ+\lambda I_L)w+\gamma L\tag{2}
$$

$$
(Z^\top HZ+\lambda I_L)w=-Z^\top g\tag{3}
$$

**Optimization / Update Rule:** Define $S_j=G_j^2/(H_j+\lambda)$. For left, right and parent nodes, the gain is $(S_L+S_R-S_P)/2-\gamma$. Here $S_L$ and $S_R$ refer to children and $S_P$ to their parent. Keep profitable, admissible splits and apply the displayed weights.

**Worked example**

$$
Z=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix},\quad g=\begin{bmatrix}2\\2\\-2\\-2\end{bmatrix},\quad H=I_4,\quad\lambda=2\tag{4}
$$

$$
\begin{bmatrix}4&0\\0&4\end{bmatrix}w=-\begin{bmatrix}4\\-4\end{bmatrix}\quad\Longrightarrow\quad w=\begin{bmatrix}-1\\1\end{bmatrix}\tag{5}
$$

Each diagonal entry is a leaf Hessian sum plus 2. The unsplit gradient sum is zero. At $\gamma=1$ the net gain is $\tfrac12(16/4+16/4)-1=3$ before learning-rate shrinkage.

**Trace one matrix entry**

![Opposite gradients cancel in the parent. Routing Zᵀ (2 by 4) times Row gradients (4 by 1) gives Leaf gradients (2 by 1). Row 2, column 1 gives −4.](../diagrams/matrix/34_xgboost.svg)

The right gradient sum is −4. Changing sign and dividing by the regularized curvature 4 produces a correction of +1.

**Key Assumptions:** A twice-differentiable loss with usable nonnegative curvature and adequate support in each leaf.

#### Further analysis

**What does an absolute penalty do to the next leaf?**

Add an absolute penalty to a quadratic leaf objective. Find the exact minimum and the condition under which the optimal leaf contributes zero.

<details>
<summary>Worked argument</summary>

Let $G$ and $H$ sum the first and second derivatives in a leaf. Write $\lambda$ for the quadratic penalty and $\alpha$ for the absolute penalty. Assume $H+\lambda>0$. The local cost is $Gw+(H+\lambda)w^2/2+\alpha|w|$.

$$
w^*=-\frac{\operatorname{sign}(G)\max(|G|-\alpha,0)}{H+\lambda}.\tag{6}
$$

At zero the allowable derivatives form $[G-\alpha,G+\alpha]$. If this interval contains zero the best update vanishes. Otherwise differentiate on the side opposite the sign of $G$. The quadratic penalty shrinks active values while the absolute penalty introduces the cutoff.

</details>

[Full lecture and related problem](../lectures/34_xgboost.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| reg_lambda | Leaf shrinkage | Extreme updates | Tiny corrections |
| gamma | Minimum split benefit | Spurious splits | Blocks useful branches |
| max_depth | Interaction complexity | Weak trees | Expensive deep trees |

**Strengths (Pros):**

- Explicit complexity costs
- Efficient histogram search

**Weaknesses (Cons):**

- Many coupled settings
- Can overfit small leaves

**Time & Space Complexity:** With $T$ rounds, $d$ features, $b$ bins, depth $D$ and at most $L$ leaves, a basic histogram implementation takes $O(Td(nD+bL))$ time and $O(nd+dbL+TL)$ space including cached histograms. Predict in $O(TD)$ time and constant scratch.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Plot validation error by boosting round. Compare tree depth and gain as gamma increases.

**Before the experiment.** With exactly the same candidate split, can stronger weight regularization alone make it unprofitable?

**Practice:** [Open the Colab notebook](../notebooks/34_xgboost.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** The optimal leaf value uses a negative gradient sum. Dropping the minus sign sends the update uphill.
- **Related Topics:** [Gradient Boosting Machines (GBM)](33_gradient_boosting.md) · [LightGBM](35_lightgbm.md) · [Histogram-based Gradient Boosting](38_histogram_boosting.md)

#### Problems

1. Why can we solve the system one leaf at a time?
2. Add an absolute penalty to a quadratic leaf objective. Find the exact minimum and the condition under which the optimal leaf contributes zero.
3. Compare the closed-form answer with a grid search for positive, small and negative gradient sums.

<details>
<summary>Check your reasoning</summary>

Different leaf indicator columns never overlap on a row. Since $H$ is diagonal, all off-diagonal entries of $Z^\top HZ$ vanish. Positive diagonal curvature after regularization makes each minimizer unique.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/34_xgboost.ipynb)

# 03.6k · Histogram-based Gradient Boosting

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/38_histogram_boosting.md) · [Worked matrix example](../lectures/38_histogram_boosting.md#worked-matrix-example) · [Colab notebook](../notebooks/38_histogram_boosting.ipynb)

### 1. The Big Picture (What & Why)

**How does binning reduce the number of candidate thresholds?**

- **What is it?** Histogram boosting groups nearby feature values into ordered bins. It speeds up tree fitting by comparing cuts between bins.
- **Why do we use it?** Testing every distinct value repeatedly is expensive. A short list of ordered bins reduces the number of candidate thresholds.
- **Real-World Analogy:** Sort parcels into weight bands, then compare cuts between whole bands.
- **Best Used For:** Large numeric tables with repeated values, missing entries or many potential split points.

### 2. How It Works (Intuition & Algorithm)

1. Learn bin edges on training features.
2. Accumulate gradients and curvatures per bin and scan cumulative totals.
3. Choose the best valid cut, fit leaf corrections and add a scaled tree. Route new values using learned thresholds.

### 3. Visual / Diagram

```text
values:  1  2 | 5  6 | 9
bins:    0  0 | 1  1 | 2
cuts:         ^      ^   only between bins
```

![Three bins contain gradient totals 3, −1 and −2 and row counts 2, 1 and 1. The gains at the two candidate boundaries are 4.5 and 8/3.](../diagrams/38_histogram_boosting.svg)

*The first boundary wins. The first two rows share bin 0, so a split between those two observations is unavailable.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. There are $b-1$ potential internal cuts for $b$ bins, before removing boundaries that produce invalid children.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $B,\ L$ | $n\times b,\ (b-1)\times b$ | One-hot bin matrix for $n$ rows and $b$ ordered bins, then the cumulative mask $L_{ij}=\mathbf1[j\le i]$. |
| $g,\ G$ | $n\times1,\ 1$ | Individual gradients and their parent sum. $\mathbf1_n$ is the column of unit curvatures for half squared loss. |
| $G_L,\ H_L,\ G_R,\ H_R$ | $(b-1)\times1$ | Left and right gradient and curvature sums at every candidate boundary. |
| $\Delta_i,\ \lambda$ | $1$ | Reduction in approximate loss for cut $i$ and optional L2 penalty. The example sets $\lambda=0$. |
| $w_j,\ \eta$ | $1$ | Correction for leaf $j$ and learning rate applied to the tree. |

**Model / Hypothesis Equation (Normal Form):** $F_t(x)=F_{t-1}(x)+\eta w_{j(x)}$ with learning rate $\eta$ and new leaf value $w_{j(x)}$.

**Loss / Objective Function:** For half squared error $(f_i-y_i)^2/2$ the gradient is $g_i=f_i-y_i$. The gain $\Delta_i$ compares left and right error reductions with the unsplit node for cut $i$.

**How the equations follow**

A leaf receiving constant update $w$ has quadratic loss change $Gw+Hw^2/2$ for gradient sum $G$ and curvature sum $H$. Its derivative vanishes at $w=-G/H$. Substitution gives $-G^2/(2H)$.

$$
\text{gain}=\frac{G_L^2}{2H_L}+\frac{G_R^2}{2H_R}-\frac{G^2}{2H}.\tag{1}
$$

The ones column $\mathbf1_{b-1}$ repeats the parent total for each possible cut. For half squared loss, $H$ is simply the number of observations in a node. Pool gradients and counts within bins, then scan their prefixes. Only consider boundaries with nonempty, sufficiently large children. Subtracting the parent improvement gives the gain below.

**Matrix form**

$$
[G_L,\ H_L]=LB^\top[g,\ \mathbf1_n],\quad G_R=G\mathbf1_{b-1}-G_L,\quad H_R=n\mathbf1_{b-1}-H_L\tag{2}
$$

$$
\Delta_i=\tfrac12\left(\frac{G_{L,i}^2}{H_{L,i}}+\frac{G_{R,i}^2}{H_{R,i}}-\frac{G^2}{n}\right),\quad G=\mathbf1_n^\top g\tag{3}
$$

The multiplication by $B^\top$ aggregates rows into bins. The multiplication by $L$ accumulates consecutive bins. These are different operations, and only the second depends on the order of the bins.

**Optimization / Update Rule:** Choose a valid cut maximizing gain. With L2 leaf strength $\lambda$, replace each curvature denominator $H$ by $H+\lambda$ and set each leaf to $-G/(H+\lambda)$ for its gradient sum $G$.

**Worked example**

$$
B^\top=\begin{bmatrix}1&1&0&0\\0&0&1&0\\0&0&0&1\end{bmatrix},\quad g=\begin{bmatrix}2\\1\\-1\\-2\end{bmatrix}\tag{4}
$$

$$
[G_L,\ H_L]=\begin{bmatrix}1&0&0\\1&1&0\end{bmatrix}\begin{bmatrix}3&2\\-1&1\\-2&1\end{bmatrix}=\begin{bmatrix}3&2\\2&3\end{bmatrix}\tag{5}
$$

The parent gradient sum is zero. The first gain is $\tfrac12(9/2+9/2)=4.5$. The second is $\tfrac12(4/3+4)=8/3$. Split after the first bin. Cumulative sums replace the explicit prefix matrix.

**Trace one matrix entry**

![Pool gradients before the prefix scan. Bin mask Bᵀ (3 by 4) times Gradient and Hessian (4 by 2) gives Bin totals (3 by 2). Row 1, column 1 gives 3.](../diagrams/matrix/38_histogram_boosting.svg)

The first two gradients are stored only as their sum, 3. A later threshold scan cannot retrieve the split between those rows.

**Key Assumptions:** Binning retains enough detail. There are sufficient observations in each child for stable updates.

#### Further analysis

**Which side should receive missing observations?**

An observed left group has responses 0 and 2, a right group has 8 and 10, and one feature value is missing with response 3. Derive the cheaper default direction under squared loss.

<details>
<summary>Worked argument</summary>

Adding a value $y$ to a group of size $m$ and mean $u$ moves its mean by $(y-u)/(m+1)$. Write $d=(y-u)/(m+1)$. The old residuals sum to zero, so shifting their fitted mean adds $md^2$ to squared error. The new row adds $(y-u-d)^2=m^2d^2$. Summing gives

$$
\Delta\operatorname{SSE}=\frac{m}{m+1}(y-u)^2.\tag{6}
$$

The left cost increases by $8/3$ while the right increases by 24. The training procedure can store the cheaper direction for future missing inputs. Prediction then uses that stored rule without needing a future response. Multiple missing rows must be scored as a group.

</details>

[Full lecture and related problem](../lectures/38_histogram_boosting.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| max_bins | Cut resolution | Merges useful thresholds | More scanning and memory |
| max_leaf_nodes | Regions per tree | Misses interactions | Tiny leaves |
| learning_rate | Update size | Needs more trees | Unstable improvements |

**Strengths (Pros):**

- Fast candidate scans
- Native missing-value routing in the example

**Weaknesses (Cons):**

- Within-bin detail lost
- Less benefit on tiny data

**Time & Space Complexity:** For $T$ rounds, $d$ features, depth $D$ and $J$ leaves, basic histogram training after binning costs $O(Td(nD+bJ))$ time and $O(nd+Jdb+TJ)$ space including cached histograms. Score in $O(TD)$ time with constant scratch.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Scaling is unnecessary. HistGradientBoostingRegressor can route missing numeric values. Mark categorical features explicitly or encode them inside the pipeline.

**Sanity Check:** Compare validation MAE and fit time across bin counts. If error rises sharply with fewer bins, inspect lost thresholds.

**Before the experiment.** Compare the best available split for a sharp jump before and after the first two observations are merged.

**Practice:** [Open the Colab notebook](../notebooks/38_histogram_boosting.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Bin numbers preserve order. Treating them as equally spaced continuous measurements changes the model.
- **Related Topics:** [LightGBM](35_lightgbm.md) · [XGBoost](34_xgboost.md) · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

#### Problems

1. Can additional rounds recover the missing cut between the first two observations?
2. An observed left group has responses 0 and 2, a right group has 8 and 10, and one feature value is missing with response 3. Derive the cheaper default direction under squared loss.
3. Refit both pairs of child means after trying both routes. Check the cost increments against the update identity.

<details>
<summary>Check your reasoning</summary>

They cannot create that cut on this feature while the bin edges are fixed. Another feature could still distinguish those observations.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/38_histogram_boosting.ipynb)

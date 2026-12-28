# 09.2b · Gradient Boosting for Forecasting

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/13_boosting.md) · [Lecture](../lectures/13_boosting.md) · [Notebook](../notebooks/13_boosting.ipynb)

### 1. The Big Picture (What & Why)

**Why can a model correct yesterday's systematic prediction mistakes?**

Gradient boosting adds short decision trees sequentially. Each learns a correction to the current prediction, such as an extra adjustment when several recent lags are high. The sequence of trees is separate from the time axis.

### 2. How It Works (Intuition & Algorithm)

~~~text
Build lag and calendar rows
     |
     v
Fit small trees to training loss gradients
     |
     v
Add shrunken corrections at each forecast origin
~~~

### 3. Visual / Diagram

![Gradient Boosting for Forecasting · Before update and After update](../diagrams/13_boosting.svg)

A two-leaf tree adds a negative correction to one region and a positive correction to another.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $F$ | current predicted column |
| $Z$ | n by J leaf indicators |
| $w$ | J leaf corrections |
| $g_i,h_i$ | first and second loss derivatives |
| $\eta$ | learning rate |
| $\lambda$ | leaf penalty |

$$
F^+=F+\eta Zw,\qquad \tilde L=\sum_i[g_i(Zw)_i+\tfrac12h_i(Zw)_i^2]+\tfrac{\lambda}{2}\|w\|^2\tag{1}
$$

Expand the loss at $F$ for a full increment $Zw$ and omit the constant. The learning rate $\eta$ shrinks that fitted increment afterward. The expansion separates by leaf because each row selects one leaf. Differentiating for leaf $j$ gives the sum of its gradients plus its penalized curvature times $w_j$.

$$
w_j=-\frac{\sum_{i:Z_{ij}=1}g_i}{\lambda+\sum_{i:Z_{ij}=1}h_i}\tag{2}
$$

With gradient and curvature sums $G_j,H_j$, the leaf objective is $G_jw_j+(H_j+\lambda)w_j^2/2$. For $H_j+\lambda>0$ its unique minimum is $-G_j^2/[2(H_j+\lambda)]$, the value used to compare parent and child leaves. For half-squared loss $g_i=F_i-y_i$ and $h_i=1$. With no penalty each leaf predicts the mean residual. XGBoost uses regularized tree objectives. LightGBM uses histogram splits and leaf-wise growth. The lab uses a small histogram booster to demonstrate this family.

#### Worked example

Multiply **Membership** by **Leaf changes**. Predict the dimensions of **Corrections** and compute its top-left entry.

![Membership times Leaf changes gives Corrections](../diagrams/matrix/13_boosting.svg)

$$
\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-2\\2\end{bmatrix}=\begin{bmatrix}-2\\-2\\2\\2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(-2) + (0)(2)=-2$. At rate 0.5 the first two forecasts fall by one and the others rise by one. The matrix maps leaf coefficients back to training rows.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tree count | number of corrections | underfit residuals | noise fitting |

**Strength.** Interactions need no manual products.

**Assumptions and limitations.** Ordinary trees predict constant values outside learned split ranges. Validate on later regimes.

**Time and space.** For M trees of depth d, inference uses $O(Md)$ comparisons and stores all tree nodes. Training repeats split search M times.

### 6. Practical Checks & Companion Notebook

**Experiment.** Choose the number of boosting rounds using an explicit later validation block. Disable automatic internal early stopping. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

**Sanity check.** Plot the validation curve. More trees may lower training loss without reducing future error.

[Open the problem set](../notebooks/13_boosting.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does the second tree predict tomorrow's residual?**

<details>
<summary>Worked solution</summary>

It models the remaining error of the first ensemble on training rows. It has no access to future realized residuals.

</details>

**Related topics.** [Linear Regression on Lag Features](../notes/12_lag_regression.md) · [Random Forest Forecasting](../notes/14_random_forests.md)

Further reading · [XGBoost](https://arxiv.org/abs/1603.02754) · [LightGBM features](https://lightgbm.readthedocs.io/en/stable/Features.html)

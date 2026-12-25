# 09.2d · Support Vector Regression for Time Series

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/15_svr.md) · [Lecture](../lectures/15_svr.md) · [Notebook](../notebooks/15_svr.ipynb)

### 1. The Big Picture (What & Why)

**What if small forecast errors are practically unimportant?**

Support vector regression (SVR) fits a smooth function that ignores errors within a tolerance tube. A nonlinear kernel lets similar historical windows influence a new forecast.

### 2. How It Works (Intuition & Algorithm)

~~~text
Standardize earlier lag rows
     |
     v
Fit a margin around the regression function
     |
     v
Compare each new window with support vectors
~~~

### 3. Visual / Diagram

![Support Vector Regression for Time Series · Upper edge and Lower edge](../diagrams/15_svr.svg)

The center forecast is midway between the curves. Deviations of at most one incur no tube loss.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x_i$ | p standardized lags |
| $y_i$ | future scalar target |
| $f_i$ | prediction for row i |
| $\epsilon$ | tube radius |
| $C$ | penalty strength |
| $w$ | feature-space weights |
| $b$ | bias |

$$
L=\tfrac12\|w\|^2+C\sum_i\max(0,|y_i-f_i|-\epsilon),\qquad f_i=w^\top\phi(x_i)+b\tag{1}
$$

Every component of $w$ perpendicular to the span of the mapped training rows $\phi(x_i)$ changes no training prediction and increases the norm. The optimum therefore lies in their span. Write its coefficients as $a$.

$$
K_{ij}=e^{-\gamma\|x_i-x_j\|^2},\qquad f=Ka+b\mathbf1\tag{2}
$$

This radial kernel measures similarity without forming the feature map. For new rows use the query-to-training kernel matrix. Only nonzero coefficients contribute. Standardize within each training fold so distances do not import later scale information.

#### Worked example

Multiply **Kernel rows** by **Dual weights**. Predict the dimensions of **Centered scores** and compute its top-left entry.

![Kernel rows times Dual weights gives Centered scores](../diagrams/matrix/15_svr.svg)

$$
\begin{bmatrix}1&1/2\\1/2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-2\end{bmatrix}=\begin{bmatrix}1\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1/2)(-2)=1$. The scores are one and minus one. Adding a bias of four gives five and three. A negative coefficient offsets a similar training pattern.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Kernel gamma | locality | nearly constant similarities | isolated training points |

**Strength.** The tube makes the tolerance explicit.

**Assumptions and limitations.** Forecasts far from all support windows tend toward the bias.

**Time and space.** A full kernel costs $O(n^2)$ memory. One prediction with s support vectors costs $O(sp)$, and fitting can be superquadratic.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit a scaler and SVR in one pipeline and vary kernel locality. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

**Sanity check.** Inspect the two extreme settings. A narrow kernel may give very small similarities for later windows.

[Open the problem set](../notebooks/15_svr.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does zero tube loss mean perfect predictions?**

<details>
<summary>Worked solution</summary>

Any absolute error up to the tube radius gives zero penalty. Report an ordinary forecast error too.

</details>

**Related topics.** [Linear Regression on Lag Features](../notes/12_lag_regression.md) · [Nearest-Neighbor Time Series Regression](../notes/16_knn.md)

Further reading · [Support vector machines](https://scikit-learn.org/stable/modules/svm.html)

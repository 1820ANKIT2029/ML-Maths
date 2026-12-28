# 09.2e · Nearest-Neighbor Time Series Regression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/16_knn.md) · [Lecture](../lectures/16_knn.md) · [Notebook](../notebooks/16_knn.ipynb)

### 1. The Big Picture (What & Why)

**What followed the last few situations most similar to today?**

Nearest-neighbor forecasting searches past windows for analogues and combines what happened next. Historical examples must include a continuation already known at the current forecast origin.

### 2. How It Works (Intuition & Algorithm)

~~~text
Create a library of completed histories
     |
     v
Measure distance to the latest window
     |
     v
Average eligible continuations
~~~

### 3. Visual / Diagram

![Nearest-Neighbor Time Series Regression · Neighbor one and Neighbor two](../diagrams/16_knn.svg)

Both analogues rise near horizon three. The point forecast can average their entire paths.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by p historical windows |
| $x$ | current window |
| $Y$ | n by H future continuations |
| $d_i$ | distance to row i |
| $w$ | n normalized neighbor weights |
| $k$ | number chosen |

$$
d_i=\|x-X_{i:}^\top\|_2,\qquad \hat y=Y^\top w\tag{1}
$$

Let $S$ contain the k closest eligible rows. For fixed nonnegative weights summing to one, $\sum_i w_i\|Y_{i:}^\top-z\|^2$ has gradient $2(z-Y^\top w)$ and Hessian $2I$. Its unique minimum is the weighted path. A common stabilized weighting is

$$
w_i=\frac{\mathbf1[i\in S]/(d_i+\epsilon)}{\sum_{j\in S}1/(d_j+\epsilon)}\tag{2}
$$

Choose $\epsilon>0$ or handle exact matches separately. Require each historical endpoint plus H to be no later than the current origin. Scaling or per-window normalization changes what similarity means.

#### Worked example

Multiply **Future paths transpose** by **Neighbor weights**. Predict the dimensions of **Mean path** and compute its top-left entry.

![Future paths transpose times Neighbor weights gives Mean path](../diagrams/matrix/16_knn.svg)

$$
\begin{bmatrix}3&4\\4&5\\7&6\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}13/4\\17/4\\27/4\end{bmatrix}\tag{3}
$$

The first entry is $(3)(3/4) + (4)(1/4)=13/4$. The first two predicted values are 3.25 and 4.25. Reusing the same weights across horizons gives a coherent average of historical paths.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbor count | degree of averaging | sensitive to one match | distinct regimes blurred |

**Strength.** Forecasts can be traced to actual precedents.

**Assumptions and limitations.** Near-duplicate overlapping windows inflate apparent sample size. Trending series may lack useful neighbors.

**Time and space.** Brute-force comparison costs $O(np)$ plus selection and $O(kH)$ averaging. Storage is $O(n(p+H))$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare numbers of neighbors using a training-only scaler and known one-step outcomes. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

**Sanity check.** Check whether nearby seasonal examples outperform the baseline before selecting a larger neighborhood.

[Open the problem set](../notebooks/16_knn.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why can the closest window be unusable?**

<details>
<summary>Worked solution</summary>

If it ends yesterday and the forecast horizon is seven days, six days of its continuation remain unknown.

</details>

**Related topics.** [Random Forest Forecasting](../notes/14_random_forests.md) · [MERLIN · Discord Discovery Across Lengths](../notes/41_merlin.md)

Further reading · [Nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html)

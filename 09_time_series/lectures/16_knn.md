# 09.2e · Nearest-Neighbor Time Series Regression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/16_knn.md) · [Lecture](../lectures/16_knn.md) · [Notebook](../notebooks/16_knn.ipynb)

**Syllabus coverage.** k-NN Regression for TS

## 1. What followed the last few situations most similar to today?

Nearest-neighbor forecasting searches past windows for analogues and combines what happened next. Historical examples must include a continuation already known at the current forecast origin.

![Nearest-Neighbor Time Series Regression · Neighbor one and Neighbor two](../diagrams/16_knn.svg)

Both analogues rise near horizon three. The point forecast can average their entire paths.

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Future paths transpose** by **Neighbor weights**. Predict the dimensions of **Mean path** and compute its top-left entry.

![Future paths transpose times Neighbor weights gives Mean path](../diagrams/matrix/16_knn.svg)

$$
\begin{bmatrix}3&4\\4&5\\7&6\end{bmatrix}\quad\times\quad\begin{bmatrix}3/4\\1/4\end{bmatrix}=\begin{bmatrix}13/4\\17/4\\27/4\end{bmatrix}\tag{3}
$$

The first entry is $(3)(3/4) + (4)(1/4)=13/4$. The first two predicted values are 3.25 and 4.25. Reusing the same weights across horizons gives a coherent average of historical paths.

### Why do concentrated weights increase variance?

At a fixed horizon condition on the selected windows and weights. Suppose the corresponding outcomes have independent errors with identical conditional variance $\sigma^2$. Squaring each weight before summation gives the variance of the weighted mean.

$$
\operatorname{Var}(\hat y)=\sigma^2\sum_i w_i^2,\qquad n_{\rm eff}=1/\sum_iw_i^2\tag{4}
$$

Equate the variance above to $\sigma^2/n_{\rm eff}$ for an equally weighted independent sample. Weights 0.75 and 0.25 behave like 1.6 equally weighted independent observations. Overlapping historical windows can add covariance terms and further reduce the benefit of averaging.

## 4. Why can the closest window be unusable?

If it ends yesterday and the forecast horizon is seven days, six days of its continuation remain unknown.

### Can a weighted average exceed all neighbors?

Nonnegative weights summing to one put each prediction between the smallest and largest continuation at its horizon. This limits trend extrapolation.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbor count | degree of averaging | sensitive to one match | distinct regimes blurred |

**Strength.** Forecasts can be traced to actual precedents.

**Assumptions and limitations.** Near-duplicate overlapping windows inflate apparent sample size. Trending series may lack useful neighbors.

**Time and space.** Brute-force comparison costs $O(np)$ plus selection and $O(kH)$ averaging. Storage is $O(n(p+H))$.

## 6. Experiment

Compare numbers of neighbors using a training-only scaler and known one-step outcomes. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

<details>
<summary>Worked solution</summary>

Check whether nearby seasonal examples outperform the baseline before selecting a larger neighborhood.

</details>

## 7. Problem set

1. Why can the closest window be unusable?
2. Can a weighted average exceed all neighbors?
3. Compare numbers of neighbors using a training-only scaler and known one-step outcomes. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

[Open the problem set](../notebooks/16_knn.ipynb) · [Random Forest Forecasting](../notes/14_random_forests.md) · [MERLIN · Discord Discovery Across Lengths](../notes/41_merlin.md)

Further reading · [Nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html)

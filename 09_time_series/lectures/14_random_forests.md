# 09.2c · Random Forest Forecasting

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/14_random_forests.md) · [Lecture](../lectures/14_random_forests.md) · [Notebook](../notebooks/14_random_forests.ipynb)

**Syllabus coverage.** Random Forests

## 1. Can averaging many noisy tree forecasts make them more stable?

A random forest fits trees to different resamples and feature subsets of historical lag rows. A regression prediction averages the trees. Diversity matters because trees that make the same errors provide little variance reduction.

![Random Forest Forecasting · Tree one and Mean of two trees](../diagrams/14_random_forests.svg)

The second tree offsets some of the fluctuations of the first. Smoothness alone does not establish accuracy.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $P$ | n query rows by M tree predictions |
| $M$ | tree count |
| $w$ | uniform tree weights |
| $\sigma^2$ | individual error variance |
| $\rho$ | common pairwise error correlation |

$$
\hat y=Pw,\qquad w=\mathbf1/M\tag{1}
$$

For one query collect tree errors in a vector with covariance $\Sigma$. The average prediction error has variance $w^\top\Sigma w$. The sum includes M variances and $M(M-1)$ ordered covariance terms.

$$
\operatorname{Var}(\bar e)=\sigma^2\left(\rho+\frac{1-\rho}{M}\right)\tag{2}
$$

The expression assumes equal variances and a common correlation. As the forest grows the shared error persists. Train only on earlier dates. Out-of-bag scores are not chronological backtests because later rows can affect earlier predictions.

## 3. A worked example

Multiply **Tree forecasts** by **Weights**. Predict the dimensions of **Ensemble** and compute its top-left entry.

![Tree forecasts times Weights gives Ensemble](../diagrams/matrix/14_random_forests.svg)

$$
\begin{bmatrix}2&4\\5&3\\3&5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}3\\4\\4\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1/2) + (4)(1/2)=3$. The first forecast is three and the second four. Averaging rows across dates instead of across columns would mix different targets.

### What is the limit of adding trees?

Write each tree error as a common shock plus an independent fluctuation. Let total variance be nine and pairwise correlation one third. The common component then contributes variance three.

$$
\operatorname{Var}(\bar e_M)=3+6/M,\qquad \operatorname{Var}(\bar e_{10})=3.6\tag{4}
$$

Going from ten trees to 100 removes only 0.54 variance units. To improve beyond the floor, investigate shared sources of error such as missing holiday information.

## 4. Can infinite trees remove bias?

Conditional on a fixed training set and query, independent tree randomizations with finite mean give convergence of their average to the conditional expected tree prediction by the law of large numbers. Any gap between that expectation and the true conditional mean remains.

### How large is the reduction at correlation 0.5?

For ten trees the variance fraction is $0.5+0.5/10=0.55$. At 100 trees it is 0.505. Lowering correlation may matter more than adding trees.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Leaf size | observations per prediction | memorized windows | rare regimes smoothed |

**Strength.** Captures nonlinear lag interactions.

**Assumptions and limitations.** Standard leaf averages cannot extrapolate beyond the training response range.

**Time and space.** For M balanced trees of depth d, scoring takes $O(Md)$ time. Full trees can store $O(Mn)$ nodes.

## 6. Experiment

Compare minimum leaf sizes on the same dates. Check the range of predictions for the selected forest. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

<details>
<summary>Worked solution</summary>

Each squared-error leaf mean is a convex combination of training responses. Averaging those means preserves both the lower and upper training bounds.

</details>

## 7. Problem set

1. Can infinite trees remove bias?
2. How large is the reduction at correlation 0.5?
3. Compare minimum leaf sizes on the same dates. Check the range of predictions for the selected forest. Use the first 168 observations for fitting, the next 36 for selection and the final 36 for a single test. Lag features update after each actual arrives, so these are rolling one-step predictions.

[Open the problem set](../notebooks/14_random_forests.ipynb) · [Gradient Boosting for Forecasting](../notes/13_boosting.md) · [Nearest-Neighbor Time Series Regression](../notes/16_knn.md)

Further reading · [Ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html) · [Time series cross-validation](https://otexts.com/fpp3/tscv.html)

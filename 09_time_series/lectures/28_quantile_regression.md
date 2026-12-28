# 09.4a · Quantile Regression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/28_quantile_regression.md) · [Lecture](../lectures/28_quantile_regression.md) · [Notebook](../notebooks/28_quantile_regression.ipynb)

**Syllabus coverage.** Quantile Regression

## 1. Why forecast the 90th percentile instead of average demand?

If shortages cost more than surplus, a high conditional quantile can be a better planning target than the mean. Quantile regression changes the penalty for each direction of error.

![Quantile Regression · Median and Upper quantile](../diagrams/28_quantile_regression.svg)

The upper curve separates from the median as conditional variability increases.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by p lag design |
| $y$ | n future targets |
| $\beta$ | coefficients |
| $\tau$ | quantile level between zero and one |
| $r$ | target minus prediction |
| $\rho_\tau$ | pinball loss |

$$
r=y-X\beta,\qquad \rho_\tau(u)=u(\tau-\mathbf1[u<0]),\qquad L=\frac1n\sum_i\rho_\tau(r_i)\tag{1}
$$

For prediction a, an underprediction contributes slope $-\tau$ in a. An overprediction contributes $1-\tau$. Average these slopes conditional on the features. For an integrable outcome, bounded one-sided slopes permit averaging. The left derivative is $P(Y<a\mid x)-\tau$ and the right is $P(Y\le a\mid x)-\tau$. Since the loss is convex, a minimum occurs when this interval contains zero. With no atom at $a$ the two derivatives coincide.

$$
0\in\partial_\beta L,\qquad g=\frac1nX^\top(\mathbf1[r<0]-\tau\mathbf1)\tag{2}
$$

The inclusion is the optimality condition. The displayed $g$ uses the left slope at ties before multiplying by $X^\top/n$. Even at a minimizer this particular choice can be nonzero. Subtract a positive step times g or solve a linear program. For atoms, valid quantiles satisfy $P(Y<a)\le\tau\le P(Y\le a)$.

## 3. A worked example

Multiply **Features** by **Quantile coefficients**. Predict the dimensions of **Quantile estimates** and compute its top-left entry.

![Features times Quantile coefficients gives Quantile estimates](../diagrams/matrix/28_quantile_regression.svg)

$$
\begin{bmatrix}1&1\\1&2\\1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\2\end{bmatrix}=\begin{bmatrix}5\\7\\9\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3) + (1)(2)=5$. The estimates are 5, 7 and 9. An actual value eight against seven costs 0.9 at the 90th percentile. Actual six costs 0.1.

### Where can a quantile lie when outcomes repeat?

Suppose the observations are one, two, two and ten. The empirical distribution jumps from one quarter just below two to three quarters at two.

$$
F(2^-)=1/4,\quad F(2)=3/4,\qquad 1/4\le\tau\le3/4\tag{4}
$$

Two minimizes the empirical pinball loss for every quantile level in this range. At the upper endpoint, any prediction between two and ten also minimizes the loss. A zero derivative need not exist at the optimum.

## 4. What does the median minimize?

At level 0.5 each residual costs half its absolute value, so the set of minimizers is unchanged by dropping the factor one half.

### What if a missed unit costs four and an extra unit costs one?

Normalize costs by their sum. The underprediction slope magnitude is $4/(4+1)=0.8$, so the target is the conditional 80th percentile.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Quantile level | relative shortage cost | shortages frequent | excess capacity |

**Strength.** Targets asymmetric decisions directly.

**Assumptions and limitations.** Extreme quantiles require many tail observations. Fit multiple levels with crossing checks.

**Time and space.** A dense subgradient pass takes $O(np)$ time and $O(p)$ gradient space beyond stored rows.

## 6. Experiment

Compute pinball losses over a grid of constant predictions for a skewed demand sample.

<details>
<summary>Worked solution</summary>

The upper-quantile objective should minimize farther right than the median objective.

</details>

## 7. Problem set

1. What does the median minimize?
2. What if a missed unit costs four and an extra unit costs one?
3. Compute pinball losses over a grid of constant predictions for a skewed demand sample.

[Open the problem set](../notebooks/28_quantile_regression.ipynb) · [Conformalized Quantile Regression](../notes/29_cqr.md) · [Temporal Fusion Transformer](../notes/31_tft.md)

Further reading · [Quantile regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html)

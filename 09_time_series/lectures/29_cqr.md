# 09.4b · Conformalized Quantile Regression

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/29_cqr.md) · [Lecture](../lectures/29_cqr.md) · [Notebook](../notebooks/29_cqr.ipynb)

**Syllabus coverage.** CQR

## 1. How can we calibrate an interval whose width changes with the input?

CQR starts with lower and upper conditional quantiles. A later calibration sample estimates a shared correction for missed endpoints while preserving variation in the original interval widths.

![Conformalized Quantile Regression · Calibrated lower and Calibrated upper](../diagrams/29_cqr.svg)

The gap can vary by origin. A common correction shifts both endpoints outward or inward by equal amounts.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $l,u$ | ordered endpoint columns |
| $y$ | calibration targets |
| $n$ | calibration size |
| $\alpha$ | target miscoverage |
| $s$ | signed scores |
| $q$ | ranked correction |

$$
s=\max(l-y,y-u),\qquad k=\lceil(n+1)(1-\alpha)\rceil,\quad q=s_{(k)}\tag{1}
$$

Take coordinatewise maxima and the kth smallest score, using positive infinity if k exceeds n. For a new response, requiring both signed misses to be at most q gives two inequalities. Rearranging yields

$$
l-q\le y\le u+q,\qquad [l',u']=[l,u]+\mathbf1[-q,q]\tag{2}
$$

The original score can be negative, shrinking a conservative interval. Using a score floored at zero prevents shrinkage. For $0<\alpha<1$, assume the $n$ calibration scores and the new score are exchangeable after fitting. Break ties uniformly at random. The new rank among $n+1$ scores is uniform, and rank at most $k$ implies the new score is at most $q$. This also holds for $k=n+1$ with $q=+\infty$. Thus marginal coverage is at least $k/(n+1)\ge1-\alpha$. Including all ties can increase it. Time order alone does not ensure that assumption. Check later coverage by horizon and regime.

## 3. A worked example

Multiply **Signed endpoints** by **Lower upper actual**. Predict the dimensions of **Endpoint errors** and compute its top-left entry.

![Signed endpoints times Lower upper actual gives Endpoint errors](../diagrams/matrix/29_cqr.svg)

$$
\begin{bmatrix}1&0&-1\\0&-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\7\\9\end{bmatrix}=\begin{bmatrix}-6\\2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3) + (0)(7) + (-1)(9)=-6$. The two deviations are minus six and two. Their maximum is two, the minimum outward expansion needed for this target.

### Why can the calibration correction be negative?

For a proposed interval [2,10], an observation of six has signed score minus four. Suppose the selected calibration order statistic is minus one.

$$
[l-q,u+q]=[2-(-1),10+(-1)]=[3,9]\tag{4}
$$

An overly wide initial interval may shrink. For a very narrow future interval the endpoints can cross. Treat an empty set explicitly or choose a conservative rule that clips the correction below at zero.

## 4. Can a correction decrease average width?

Yes. For $q<0$ the resulting width is $\max(0,u-l+2q)$. If the endpoints reverse, the corresponding prediction set is empty.

### What rank is used for 19 scores at 90 percent coverage?

Compute $\lceil20(0.9)\rceil=18$. Choosing the interpolated empirical 90th percentile instead can change the finite-sample rule.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Calibration length | number and recency of scores | coarse ranks | stale regimes |

**Strength.** Retains adaptive base widths.

**Assumptions and limitations.** Keep calibration separate from quantile fitting and hyperparameter selection. Resolve crossing before scoring.

**Time and space.** Scoring takes $O(n)$ time and sorting $O(n\log n)$ with $O(n)$ storage. Applying the correction is constant time.

## 6. Experiment

Use a fixed seasonal quantile rule and later calibration block. Check empirical coverage and width on an untouched chronological tail.

<details>
<summary>Worked solution</summary>

A finite test fraction may differ from the requested level. Verify the score inequality exactly.

</details>

## 7. Problem set

1. Can a correction decrease average width?
2. What rank is used for 19 scores at 90 percent coverage?
3. Use a fixed seasonal quantile rule and later calibration block. Check empirical coverage and width on an untouched chronological tail.

[Open the problem set](../notebooks/29_cqr.ipynb) · [Quantile Regression](../notes/28_quantile_regression.md) · [Conformal Prediction Intervals](../notes/34_conformal.md)

Further reading · [Conformalized quantile regression](https://arxiv.org/abs/1905.03222) · [Conformal prediction for time series](https://arxiv.org/abs/2107.07511)

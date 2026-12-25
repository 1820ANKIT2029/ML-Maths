# 09.6h · Change Points · PELT, BOCPD and ruptures

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/49_change_points.md) · [Lecture](../lectures/49_change_points.md) · [Notebook](../notebooks/49_change_points.ipynb)

**Syllabus coverage.** Change-Point Detection (PELT, BOCPD, ruptures)

## 1. When should a lasting shift become a new regime?

An isolated spike may justify a warning. A lasting shift can justify a new baseline. Offline segmentation finds boundaries using the complete record. Bayesian online change-point detection tracks the age of the current regime as observations arrive.

![Change Points · PELT, BOCPD and ruptures · Data and Segment means](../diagrams/49_change_points.svg)

One boundary after time four explains a persistent jump. A large penalty could suppress it.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y_{s+1:t}$ | observations after s through t |
| $C(s,t)$ | best within-segment squared error |
| $F(t)$ | optimal penalized cost for prefix through t |
| $\beta$ | positive cost per change |
| $r$ | run length |
| $H(r)$ | prior chance of reset after age r |

$$
C(s,t)=\min_\mu\sum_{i=s+1}^t(y_i-\mu)^2,\qquad F(0)=-\beta,\quad F(t)=\min_{0\le s<t}\{F(s)+C(s,t)+\beta\}\tag{1}
$$

The minimizing mean is the segment average. Prefix sums of values and squares give C in constant time. Store each winning s and trace backward. The initial offset avoids charging for the first segment. For unrestricted squared-error segments, if $F(s)+C(s,t)>F(t)$, splitting at t dominates s for every later end. Pruned exact linear time (PELT) segmentation removes such candidates. In ruptures use an L2 cost and unit jump to search every eligible date.

$$
p_t=\frac{A\,\operatorname{diag}(g_t)p_{t-1}}{\mathbf1^\top A\,\operatorname{diag}(g_t)p_{t-1}},\quad A_{0r}=H(r),\qquad A_{r+1,r}=1-H(r)\tag{2}
$$

In this BOCPD convention the boundary follows the new reading. Vector $p_{t-1}$ holds posterior run probabilities, $g_t(r)$ is the predictive density of the reading under age r and other transition entries are zero. Update sufficient statistics for each surviving run. With constant hazard the reset probability is constant in this convention. Monitor mass on short runs or a collapse in the most probable age.

## 3. A worked example

Multiply **Run transitions** by **Evidence weights**. Predict the dimensions of **Unnormalized mass** and compute its top-left entry.

![Run transitions times Evidence weights gives Unnormalized mass](../diagrams/matrix/49_change_points.svg)

$$
\begin{bmatrix}1/5&1/5\\4/5&0\\0&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\3\end{bmatrix}=\begin{bmatrix}4/5\\4/5\\12/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/5)(1) + (1/5)(3)=4/5$. The masses are 0.8, 0.8 and 2.4. Divide by four to obtain probabilities 0.2, 0.2 and 0.6. The evidence weights already include prior run probabilities.

### How large a jump justifies a split?

Consider two adjacent blocks of lengths m and n with means a and b. Expand squared deviations around the pooled mean $(ma+nb)/(m+n)$. Within each block deviations from its own mean sum to zero.

$$
C_{\rm pooled}-C_{\rm left}-C_{\rm right}=\frac{mn}{m+n}(a-b)^2\tag{4}
$$

Two blocks of four observations with means two and eight save 72 squared-error units. A penalty of 50 favors this split over a single pooled segment. Other possible boundaries still compete in the full optimization.

## 4. Why can pruning be exact?

Splitting cannot increase the best unpenalized squared error. A prefix already dominated after allowing a split cannot recover by extending the segment.

### What is the mean prior segment duration for constant hazard 0.05?

The duration is geometric with mean $1/0.05=20$ readings. This describes a prior expectation.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Change penalty | price of a new segment | fragmented regimes | missed shifts |

**Strength.** Dynamic programming finds a global optimum for the specified additive cost.

**Assumptions and limitations.** A variance shift may escape a mean-only model. Offline boundaries use future evidence.

**Time and space.** PELT can be linear under suitable conditions with $O(n^2)$ worst-case time and $O(n)$ state. Exact BOCPD uses $O(t)$ work and state at step t with constant-size statistics per run.

## 6. Experiment

Implement the unpruned dynamic program as a reference for PELT. Compare segmentations for several penalties.

<details>
<summary>Worked solution</summary>

The optimal number of changes cannot increase as the penalty grows. Inspect any boundary near the injected jump.

</details>

## 7. Problem set

1. Why can pruning be exact?
2. What is the mean prior segment duration for constant hazard 0.05?
3. Implement the unpruned dynamic program as a reference for PELT. Compare segmentations for several penalties.

[Open the problem set](../notebooks/49_change_points.ipynb) · [Statistical Process Control · CUSUM and EWMA](../notes/35_spc.md) · [Stationarity Tests · ADF, KPSS and Phillips–Perron](../notes/47_stationarity_tests.md)

Further reading · [PELT](https://arxiv.org/abs/1101.1438) · [Bayesian online changepoint detection](https://arxiv.org/abs/0710.3742) · [The ruptures library](https://arxiv.org/abs/1801.00826)

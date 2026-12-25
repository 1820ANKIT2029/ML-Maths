# 12.16a–c · Generalization, Capacity and Distribution Shift

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/48_generalization.md) · [Lecture](../lectures/48_generalization.md) · [Notebook](../notebooks/48_generalization.ipynb)

**Syllabus coverage.** Generalization (PAC, VC, Rademacher, SRM/ERM, NFL, MDL, Kolmogorov, Benign Overfitting, Shift Handling)

## 1. How much trust should we place in the lowest error found after searching many hypotheses?

One model can look good by luck. A guarantee covering every candidate simultaneously remains valid after selection within that class. A separate question is whether the future population matches the one sampled.

![Generalization, Capacity and Distribution Shift · For bounded loss and five percent failure probability, more data shrink the bound. A larger fixed class increases it logarithmically inside the square root.](../diagrams/48_generalization.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $\mathcal H,M$ | fixed finite class and its cardinality |
| $n$ | independent identically distributed observations |
| $L$ | n by M matrix of losses between zero and one |
| $\hat R,R$ | empirical and population risk vectors |
| $\epsilon,\delta$ | positive gap tolerance and allowed failure probability in (0,1) |

$$
\hat R=L^\top\mathbf1/n,\qquad \Pr\!\left(\max_{h\in\mathcal H}|\hat R_h-R_h|>\epsilon\right)\le 2M e^{-2n\epsilon^2}\tag{1}
$$

For a fixed hypothesis, two-sided Hoeffding gives the exponential bound with factor two. Sum the failure probabilities over M hypotheses. This union bound needs no independence between columns. Set the right side equal to the failure budget and solve for the gap.

$$
\epsilon=\sqrt{\frac{\log(2M/\delta)}{2n}},\qquad R_{\hat h}\le\hat R_{\hat h}+\epsilon\tag{2}
$$

With probability at least $1-\delta$ this holds even for the empirical risk minimizer $\hat h$. It does not automatically cover arbitrary models trained on these same evaluation labels. Condition on separate training data to analyze a fixed shortlist.

## 3. A worked example

Multiply **Losses transposed** by **Target weights**. Predict the shape of **Weighted risks** and compute its top-left entry.

![Losses transposed times Target weights gives Weighted risks](../diagrams/matrix/48_generalization.svg)

$$
\begin{bmatrix}0&1&0&0\\0&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/10\\7/10\\1/10\\1/10\end{bmatrix}=\begin{bmatrix}7/10\\1/5\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1/10) + (1)(7/10) + (0)(1/10) + (0)(1/10)=7/10$. Uniform weighting favors the first model, 0.25 versus 0.5. In a population placing 70% mass on case two, the second wins, 0.2 versus 0.7.

### When can unlabeled target inputs help estimate risk?

For covariate shift assume the conditional law of labels given inputs is unchanged and source density is positive wherever the target has mass. Multiply and divide the target expectation by source density.

$$
R_T(h)=\mathbb E_S\!\left[\frac{p_T(X)}{p_S(X)}\,\ell(h(X),Y)\right]\tag{4}
$$

S and T denote source and target. Large density ratios inflate variance. Label mechanisms that change conditional on X require further assumptions or new labels.

## 4. Why does a finite-class bound not explain every neural network?

A real-valued network usually defines an infinite class. Capacity, margins, norms or algorithm-dependent analysis can be more informative.

### Why can interpolation coexist with generalization?

Multiple functions can fit every training label. The design distribution and fitting algorithm may select one with small prediction error. This benign regime is conditional on structure and noise.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Failure budget | confidence of the bound | wide conservative interval | weak guarantee |

**Strength.** Uniform control remains valid after choosing within the fixed class.

**Assumptions and limitations.** The bound can be vacuous or irrelevant under dependency or shift.

**Time and space.** Aggregating given losses costs $O(nM)$ time and $O(M)$ streaming space. Deployment evaluates only the selected hypothesis.

| Method or check | How to use it |
|---|---|
| **PAC** | Guarantee a tolerance with high probability over samples under stated assumptions. |
| **VC dimension** | Largest sample size whose every binary labeling can be realized on some point set. |
| **Rademacher complexity** | Measure ability to correlate with independent random signs on a sample. |
| **ERM** | Minimize sample loss. |
| **SRM** | Compare classes using empirical fit plus a complexity allowance. |
| **No free lunch** | Without restrictions on labeling tasks, averaging over all labelings removes a universal prediction advantage on unseen points. |
| **MDL** | Prefer short joint descriptions of model and residual data. |
| **Kolmogorov complexity** | Length of a shortest generating program on a fixed universal machine, generally uncomputable. |
| **Benign overfitting** | Study conditions allowing interpolation with small excess risk. |
| **Shift handling** | Audit support and conditional stability before reweighting. |

## 6. Experiment

Compare finite-class bounds and simulate source and target risks under a known covariate shift.

<details>
<summary>Worked solution</summary>

Importance weighting should move the estimates toward the target. Check how the model ranking changes.

</details>

## 7. Problem set

1. Why does a finite-class bound not explain every neural network?
2. Why can interpolation coexist with generalization?
3. Compare finite-class bounds and simulate source and target risks under a known covariate shift.

[Open the problem set](../notebooks/48_generalization.ipynb) · [Time-Aware Splits](../notes/27_time_splits.md) · [Bias, Variance and Modern Learning Curves](../notes/46_bias_variance.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Generalization](https://cs229.stanford.edu/notes2020spring/cs229-notes4.pdf) · [Shift](https://arxiv.org/abs/1810.11953) · [CS229](https://github.com/maxim5/cs229-2018-autumn)

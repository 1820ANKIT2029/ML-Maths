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

Draw $n$ evaluation cases independently from the same population. Fix a nonempty finite class $\mathcal H$ **before** seeing these cases. Its $M$ columns can represent predictors fitted on a separate training sample. Condition on that sample and all training choices so each column is fixed. The entry $L_{ih}$ is the loss of predictor $h$ on case $i$, with $0\le L_{ih}\le1$.

For one fixed column, two-sided Hoeffding gives $\Pr(|\hat R_h-R_h|>\epsilon)\le2e^{-2n\epsilon^2}$. A failure of the maximum in (1) means at least one column fails. Summing the individual bounds gives $2M e^{-2n\epsilon^2}$, regardless of dependence **between** columns. Set this equal to $\delta$ and take logs to obtain $2n\epsilon^2=\log(2M/\delta)$.

$$
\epsilon=\sqrt{\frac{\log(2M/\delta)}{2n}},\qquad R_{\hat h}\le\hat R_{\hat h}+\epsilon\tag{2}
$$

With probability at least $1-\delta$, every column obeys both sides of the gap bound at once. This includes the column selected after looking at the losses. Generating new candidates from those same evaluation cases can invalidate the fixed-class argument.

### How much can selection cost relative to the best candidate?

Let $\hat h$ minimize empirical risk and let $h^\star$ minimize population risk in $\mathcal H$. On the simultaneous event, follow the comparison from the chosen model to the best available one.

$$
\begin{aligned}
R(\hat h)&\le\hat R(\hat h)+\epsilon &&\text{uniform control for the winner}\\
&\le\hat R(h^\star)+\epsilon &&\text{empirical minimization}\\
&\le R(h^\star)+2\epsilon &&\text{uniform control for the comparator}.
\end{aligned}
$$

One $\epsilon$ bounds the gap between the winner's empirical and population risks. Two are needed in this argument to compare two population risks. If the optimization routine returns a candidate whose empirical loss is at most $\eta$ above the empirical minimum, add $\eta$ in the middle line. Even an exact optimizer can only compete with the best candidate in this class.

**Numerical check.** For $M=10$, $n=1000$ and $\delta=0.05$, the gap bound is $\sqrt{\log(400)/2000}\approx0.0547$. A winning empirical loss of $0.12$ gives a population-risk upper bound of about $0.175$. Independently of that observed loss, the excess-risk bound is about $0.109$. These are bounds under the sampling assumptions, not estimates of the actual gaps.

## 3. A worked example

The same two models are evaluated across four possible cases. Model one fails only on case two. Model two fails on cases three and four. How much probability must move to case two to reverse their ranking?

![Losses transposed times Target weights gives Weighted risks](../diagrams/matrix/48_generalization.svg)

$$
\begin{bmatrix}0&1&0&0\\0&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/10\\7/10\\1/10\\1/10\end{bmatrix}=\begin{bmatrix}7/10\\1/5\end{bmatrix}\tag{3}
$$

Give case two probability $t$ and split the remaining $1-t$ equally among the other three cases. The risks are $R_1=t$ and $R_2=2(1-t)/3$. They tie at $3t=2-2t$, or $t=0.4$. Uniform weighting favors model one, $0.25$ versus $0.5$. At $t=0.7$, model two wins, $0.2$ versus $0.7$. Even exact source risks could select the wrong model for the target population.

### When can unlabeled target inputs help estimate risk?

For covariate shift assume the conditional law of labels given inputs is unchanged and source density is positive wherever the target has mass. Multiply and divide the target expectation by source density.

$$
R_T(h)=\mathbb E_S\!\left[\frac{p_T(X)}{p_S(X)}\,\ell(h(X),Y)\right]\tag{4}
$$

Here $S$ and $T$ denote source and target. In the example, the ratios are $(0.4,2.8,0.4,0.4)$ because each source probability is $1/4$. For model one the weighted loss is 2.8 on case two and zero elsewhere. Its expectation under the source is $(1/4)(2.8)=0.7$, the target risk.

The weighted loss can now exceed one. If the true ratios are known and bounded above by $B$, apply (1) to the weighted losses divided by $B$. Multiplying back gives a target-risk gap bound of $B\epsilon$. Estimated ratios introduce additional uncertainty. If the conditional label law changes or a target case has no source support, the identity in (4) need not identify the target risk.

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

1. For 20 fixed candidates, find the smallest sample size that certifies excess risk at most $0.10$ with failure probability at most $0.05$. Repeat for an optimizer with empirical suboptimality $0.02$.
2. A team tunes one hundred settings, examines the errors and invents ten more settings. Explain the problem with substituting $M=110$ into (2). Design a protocol using fresh data that gives a valid guarantee for the final shortlist.
3. In the notebook, vary the probability of case two across the ranking boundary. Compare ordinary and importance-weighted model selection over repeated samples. What happens to the range of weighted losses as the source probability of case two approaches zero?

[Open the problem set](../notebooks/48_generalization.ipynb) · [Time-Aware Splits](../notes/27_time_splits.md) · [Bias, Variance and Modern Learning Curves](../notes/46_bias_variance.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Generalization](https://cs229.stanford.edu/notes2020spring/cs229-notes4.pdf) · [Shift](https://arxiv.org/abs/1810.11953) · [CS229](https://github.com/maxim5/cs229-2018-autumn)

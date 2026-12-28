# 12.11f · Statistical Tests for Model Comparison

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/38_paired_tests.md) · [Lecture](../lectures/38_paired_tests.md) · [Notebook](../notebooks/38_paired_tests.ipynb)

**Syllabus coverage.** Statistical Testing for Model Comparison (8 tests)

## 1. How much could a model advantage change just by drawing different examples?

Compare models on the same independent units. Shared difficult cases then affect both losses. The choice of unit and the null hypothesis determine which test is defensible.

![Statistical Tests for Model Comparison · Under exchangeability, swapping model labels inside an independent pair flips the sign of its loss difference.](../diagrams/38_paired_tests.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $L$ | n by 2 matrix of losses on independent pairs |
| $d$ | A loss minus B loss per pair |
| $\bar d,s_d$ | sample mean and sample standard deviation of d |
| $S$ | matrix of sign patterns with n columns |
| $T$ | paired t statistic |

$$
d=L\begin{bmatrix}1\\-1\end{bmatrix},\qquad T=\frac{\sqrt n\,\bar d}{s_d}\tag{1}
$$

Independent identically distributed Gaussian differences with mean zero give a t reference law with n minus one degrees of freedom for nonzero variance. An alternative exact null requires joint invariance under arbitrary within-pair swaps, as with independent exchangeable pairs. Enumerate all sign flips.

$$
v=Sd/n,\qquad p=2^{-n}\sum_{j=1}^{2^n}\mathbf1[|v_j|\ge|\bar d|]\tag{2}
$$

Each entry of v is a possible mean under a swap. The two-sided p-value measures extremeness under this null. Overlapping CV fits induce dependence, so treating individual folds as independent can understate uncertainty.

## 3. A worked example

Multiply **Paired losses** by **Contrast**. Predict the shape of **Differences** and compute its top-left entry.

![Paired losses times Contrast gives Differences](../diagrams/matrix/38_paired_tests.svg)

$$
\begin{bmatrix}4&2\\5&5\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}2\\0\\-1\end{bmatrix}\tag{3}
$$

The first entry is $(4)(1) + (2)(-1)=2$. The mean is $1/3$. B has lower average loss, but among three observations there is a tie and a reversal.

### What changes for binary correctness?

Let b count cases only A gets right and c those only B gets right. Under equal marginal error rates with independent identically distributed pairs, the direction of a disagreement is a fair coin.

$$
b\mid(b+c)\sim\operatorname{Binomial}(b+c,1/2)\tag{4}
$$

Exact McNemar ignores concordant cases because neither method gains on them. With no disagreements there is no evidence of a difference.

## 4. Does a large p-value prove equivalence?

No. Demonstrating practical equivalence needs a prespecified tolerance and sufficiently narrow uncertainty.

### How should repeated observations per patient be handled?

Pair at the patient level or resample whole patients. Row swaps would invent independent evidence.

### Which symmetry justifies the reference distribution?

For $n>1$ iid $N(0,\sigma^2)$ differences with $\sigma>0$, rotate $d/\sigma$ so its first coordinate points along $\mathbf1/\sqrt n$. This coordinate is $\sqrt n\bar d/\sigma$, a standard normal. The squared length in the remaining independent coordinates is $(n-1)s_d^2/\sigma^2\sim\chi^2_{n-1}$. Their standardized ratio has the stated $t$ law.

The sign enumeration instead requires that the joint null law be unchanged by every allowed flip. For a counterexample take $d=(Z,Z)$ with $Z=\pm1$ equally likely. Each difference alone is symmetric but flipping only one creates a pair that is impossible under the null. For independent identically distributed binary pairs, equal marginal errors give equal probabilities of the two discordant outcomes after canceling the shared error probability. Conditioning on the discordance count then gives the binomial law.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Significance level | false rejection budget | low power | more false discoveries |

**Strength.** Pairing controls shared case difficulty.

**Assumptions and limitations.** Selecting the winning model on these same cases compromises the nominal test.

**Time and space.** Exact sign enumeration costs $O(n2^n)$ work and space if materialized. Sampling or streaming signs reduces memory.

| Method or check | How to use it |
|---|---|
| **Paired t** | Test a mean under independent normal differences or an appropriate large-sample approximation. |
| **Corrected resampled t** | Approximate the variance inflation from overlapping train/test splits. |
| **McNemar** | Test discordant paired binary decisions. |
| **Wilcoxon signed rank** | Use signed ranks under a symmetric difference model. |
| **Sign test** | Compare win and loss counts among non-ties. |
| **Paired permutation** | Swap within exchangeable pairs. |
| **Friedman** | Compare several algorithms using ranks over independent datasets. |
| **Nemenyi** | Compare average ranks with a multiple-comparison critical difference after a global test. |

## 6. Experiment

Enumerate the exact swap distribution and compare it with a paired t test.

<details>
<summary>Worked solution</summary>

Check that the null means occur in opposite pairs. Explain why the two p-values need not agree.

</details>

## 7. Problem set

1. Does a large p-value prove equivalence?
2. How should repeated observations per patient be handled?
3. Enumerate the exact swap distribution and compare it with a paired t test.

[Open the problem set](../notebooks/38_paired_tests.ipynb) · [Standard Cross-Validation](../notes/30_standard_cv.md) · [Fair Comparisons Between Pipelines](../notes/40_model_comparison.md)

Further reading · [Tests](https://jmlr.org/papers/v7/demsar06a.html) · [Comparison](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)

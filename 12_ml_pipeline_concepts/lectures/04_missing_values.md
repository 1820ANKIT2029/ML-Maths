# 12.4a · Missing Values

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_missing_values.md) · [Lecture](../lectures/04_missing_values.md) · [Notebook](../notebooks/04_missing_values.ipynb)

**Syllabus coverage.** Missing Values (12 methods: Mean/Median/Mode, ffill/bfill, KNN, MICE, Regression, Random Sample, Hot-Deck, Multiple, Indicator, Listwise, Pairwise, GAIN/MissForest)

## 1. What does filling a blank do to a distribution?

An empty measurement may mean a sensor failed or a test was never ordered. Imputation supplies a usable input but may erase information in the missingness pattern. Start by asking why the values disappeared.

![Missing Values · The third value is hidden. The other four average 5.5. Filling the gap pulls this observation toward the center.](../diagrams/04_missing_values.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d feature matrix |
| $M$ | observed-entry indicators |
| $Z$ | X with missing entries temporarily zeroed |
| $c$ | observed counts |
| $\mu$ | training column means |
| $J$ | all-ones matrix |

$$
c=M^\top\mathbf1,\quad\mu=\operatorname{diag}(c)^{-1}Z^\top\mathbf1,\quad X'=Z+(J-M)\operatorname{diag}(\mu)\tag{1}
$$

A column with no observations needs a declared fallback. The mean minimizes squared error on observed entries by differentiation. Median minimizes absolute error. For uncertain estimates use m completed datasets with estimates $Q_j$ and within-imputation variances $U_j$.

$$
\bar Q=\frac1m\sum_j Q_j,\quad T=\bar U+(1+1/m)\frac{\sum_j(Q_j-\bar Q)^2}{m-1}\tag{2}
$$

Rubin's pooling adds between-imputation uncertainty to mean estimated variance. It requires proper imputations and compatible analyses. Missing completely at random, missing at random given observed variables and nonignorable missingness imply different assumptions. Test sensitivity when missingness depends on the hidden value.

## 3. A worked example

Multiply **Averaging weights** by **Observed values**. Predict the shape of **Fill values** and compute its top-left entry.

![Averaging weights times Observed values gives Fill values](../diagrams/matrix/04_missing_values.svg)

$$
\begin{bmatrix}1/2&0&1/2\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\7\\8\end{bmatrix}=\begin{bmatrix}5\\7\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (0)(7) + (1/2)(8)=5$. The first estimate averages two donors. The second uses one donor. Neither replacement captures the uncertainty of a new draw.

### Why does mean imputation shrink variance?

Let r of n values be observed. Filling all others with their observed mean adds no squared deviation.

$$
v_{\rm filled}=\frac{r}{n}v_{\rm observed}\tag{4}
$$

This uses population divisors. At 60 percent observed the variance becomes 60 percent of its prior observed value.

## 4. Why add a missing indicator?

A filled zero and a measured zero become distinguishable. Monitor shifts in the collection process.

### When is backfilling unsafe?

A later observation cannot be used at a prediction time before its arrival.

### What the two averages estimate

Over $r>0$ observed values, the squared-error derivative at $a$ is $2r(a-\bar x)$ and the curvature is $2r>0$. For absolute error let $L,E,G$ count values below, equal to and above $a$. The subgradient interval is $[L-G-E,L-G+E]$. It contains zero exactly when neither side contains more than half the observations, which defines the median set.

For $m>1$ proper independent imputations given the observed data, put $\bar U=\sum_j U_j/m$ and $B=\sum_j(Q_j-\bar Q)^2/(m-1)$. Under the usual compatible large-sample model, total variance gives a within-completion term estimated by $\bar U$ and a between-completion term estimated by $B$. Averaging only $m$ draws adds Monte Carlo variance estimated by $B/m$. These give Rubin's scalar pooling rule. It is an inferential approximation, not an identity for arbitrary filled datasets.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbor count | locality of KNN fills | unstable donors | groups blurred |

**Strength.** Retains incomplete rows.

**Assumptions and limitations.** A good reconstruction score may hide biased downstream estimates.

**Time and space.** Column fills cost $O(nd)$ work and $O(d)$ state. Brute-force KNN can take $O(n^2d)$ work.

| Method or check | How to use it |
|---|---|
| **Mean, median, mode** | Choose by numeric loss or categorical frequency. |
| **Forward and backward fill** | Respect temporal ordering and entity boundaries. |
| **KNN** | Use comparable scales and shared observed coordinates. |
| **MICE** | Cycle conditional models over incomplete columns. |
| **Regression** | Predict one feature from others and consider residual uncertainty. |
| **Random sample** | Draw from an observed distribution fitted in training. |
| **Hot-deck** | Select a donor from a matching stratum. |
| **Multiple imputation** | Repeat plausible completions and pool the analyses. |
| **Indicator** | Record the original missing mask. |
| **Listwise deletion** | Drop incomplete records and reassess representativeness. |
| **Pairwise deletion** | Use available pairs for covariance, which can yield an indefinite matrix. |
| **GAIN and MissForest** | Use adversarial imputation or iterative forests for nonlinear dependence. |

## 6. Experiment

Compare mean, median and neighbor imputation inside cross-validation, then score the chosen pipeline once.

<details>
<summary>Worked solution</summary>

No imputer should see test rows during fitting. Inspect variation across folds.

</details>

## 7. Problem set

1. Why add a missing indicator?
2. When is backfilling unsafe?
3. Compare mean, median and neighbor imputation inside cross-validation, then score the chosen pipeline once.

[Open the problem set](../notebooks/04_missing_values.ipynb) · [Data Validation · Great Expectations and TFX](../notes/03_data_validation.md) · [Scaling and Normalization](../notes/08_scaling.md) · [Data Leakage Prevention](../notes/29_leakage.md)

Further reading · [Imputation](https://scikit-learn.org/stable/modules/impute.html) · [GAIN](https://proceedings.mlr.press/v80/yoon18a.html)

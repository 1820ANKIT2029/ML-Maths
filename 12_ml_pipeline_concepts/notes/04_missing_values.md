# 12.4a · Missing Values

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_missing_values.md) · [Lecture](../lectures/04_missing_values.md) · [Notebook](../notebooks/04_missing_values.ipynb)

### 1. The Big Picture (What & Why)

**What does filling a blank do to a distribution?**

An empty measurement may mean a sensor failed or a test was never ordered. Imputation supplies a usable input but may erase information in the missingness pattern. Start by asking why the values disappeared.

### 2. How It Works (Intuition & Algorithm)

~~~text
Audit missingness by feature and group
      |
      v
Estimate replacements on the training fold
      |
      v
Transform new rows with frozen estimates and optional indicators
~~~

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

### 3. Visual / Diagram

![Missing Values · The third value is hidden. The other four average 5.5. Filling the gap pulls this observation toward the center.](../diagrams/04_missing_values.svg)

The third value is hidden. The other four average 5.5. Filling the gap pulls this observation toward the center.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Averaging weights** by **Observed values**. Predict the shape of **Fill values** and compute its top-left entry.

![Averaging weights times Observed values gives Fill values](../diagrams/matrix/04_missing_values.svg)

$$
\begin{bmatrix}1/2&0&1/2\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\7\\8\end{bmatrix}=\begin{bmatrix}5\\7\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (0)(7) + (1/2)(8)=5$. The first estimate averages two donors. The second uses one donor. Neither replacement captures the uncertainty of a new draw.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Neighbor count | locality of KNN fills | unstable donors | groups blurred |

**Strength.** Retains incomplete rows.

**Assumptions and limitations.** A good reconstruction score may hide biased downstream estimates.

**Time and space.** Column fills cost $O(nd)$ work and $O(d)$ state. Brute-force KNN can take $O(n^2d)$ work.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare mean, median and neighbor imputation inside cross-validation, then score the chosen pipeline once.

**Sanity check.** No imputer should see test rows during fitting. Inspect variation across folds.

[Open the problem set](../notebooks/04_missing_values.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why add a missing indicator?**

<details>
<summary>Worked solution</summary>

A filled zero and a measured zero become distinguishable. Monitor shifts in the collection process.

</details>

**Related topics.** [Data Validation · Great Expectations and TFX](../notes/03_data_validation.md) · [Scaling and Normalization](../notes/08_scaling.md) · [Data Leakage Prevention](../notes/29_leakage.md)

Further reading · [Imputation](https://scikit-learn.org/stable/modules/impute.html) · [GAIN](https://proceedings.mlr.press/v80/yoon18a.html)

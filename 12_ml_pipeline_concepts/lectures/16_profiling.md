# 12.6d · Data Profiling and Reporting

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/16_profiling.md) · [Lecture](../lectures/16_profiling.md) · [Notebook](../notebooks/16_profiling.ipynb)

**Syllabus coverage.** Data Profiling & Reporting (9 items)

## 1. How can a summary report reveal a silent change in data collection?

Profiling compares coverage, distributions and relationships across batches. A dashboard should connect each detected change to a source, owner and investigation, especially when a new batch contains a different mixture of groups.

![Data Profiling and Reporting · Trace the jump at batch four to its data source. A changed mixture of sources can imitate a broken field.](../diagrams/16_profiling.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $G$ | group indicators with n rows |
| $M$ | missingness indicators for d columns |
| $D$ | group count diagonal |
| $p,q$ | reference and incoming frequency vectors |
| $m$ | midpoint distribution |

$$
D=\operatorname{diag}(G^\top\mathbf1),\quad R=D^{-1}G^\top M\tag{1}
$$

The product counts missing entries by group and field. Divide by each positive group size. Mark absent groups as unavailable. To compare normalized histograms with fixed bins use Jensen–Shannon divergence.

$$
m=(p+q)/2,\quad JS(p,q)=\tfrac12\sum_j[p_j\log(p_j/m_j)+q_j\log(q_j/m_j)]\tag{2}
$$

Use zero contribution for zero mass. Natural logs bound the result between zero and $\log2$. Compare against ordinary historical variation before setting alert levels.

## 3. A worked example

Multiply **Group averaging** by **Missing mask**. Predict the shape of **Rates** and compute its top-left entry.

![Group averaging times Missing mask gives Rates](../diagrams/matrix/16_profiling.svg)

$$
\begin{bmatrix}1/2&1/2&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&0\\0&1\end{bmatrix}=\begin{bmatrix}1/2&0\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (1/2)(0) + (0)(0)=1/2$. The second group has one row. Its 100 percent missing rate on column two needs the denominator alongside it.

### How should group rates be pooled?

For missing rates $r_g$ in groups of size $n_g$, divide total failures by total observations.

$$
r=\sum_g n_g r_g/\sum_g n_g\tag{4}
$$

The worked first column gives one third, while an equal-group average gives one quarter.

## 4. Why freeze bins?

Recomputing quantile bins independently can force similar counts despite a large location change.

### Why include a freshness statistic?

An apparently stable distribution can be caused by a stalled import replaying old rows.

### Why the upper bound is one bit

Both KL terms in JS are nonnegative. Whenever $p_j>0$, $m_j\ge p_j/2$, hence $\log(p_j/m_j)\le\log2$. Average over $p$ and repeat for $q$. The upper bound is attained for disjoint supports. At the lower bound, both KL terms vanish, forcing $p=q=m$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Bin count | distribution granularity | changes hidden | noisy sparse bins |

**Strength.** Comparable snapshots support investigation.

**Assumptions and limitations.** A changed input distribution need not imply declining accuracy.

**Time and space.** A streaming profile uses $O(nd)$ work and $O(db)$ storage for b bins per field.

| Method or check | How to use it |
|---|---|
| **Volume** | Compare number of rows. |
| **Schema** | Detect type and field changes. |
| **Completeness** | Report nulls with denominators. |
| **Cardinality** | Track distinct IDs. |
| **Uniqueness** | Flag repeated keys. |
| **Validity** | Count range and format failures. |
| **Distribution** | Compare frozen-bin frequencies. |
| **Freshness** | Measure source delay. |
| **Report** | Record dataset version, slice, severity and owner. |

## 6. Experiment

Compute group missing rates and compare equal-group and row-weighted summaries.

<details>
<summary>Worked solution</summary>

Reaggregated weighted rates must reproduce the original column averages.

</details>

## 7. Problem set

1. Why freeze bins?
2. Why include a freshness statistic?
3. Compute group missing rates and compare equal-group and row-weighted summaries.

[Open the problem set](../notebooks/16_profiling.ipynb) · [Data Validation · Great Expectations and TFX](../notes/03_data_validation.md) · [Generalization, Capacity and Distribution Shift](../notes/48_generalization.md)

Further reading · [TFDV](https://www.tensorflow.org/tfx/guide/tfdv) · [EDA](https://www.itl.nist.gov/div898/handbook/eda/eda.htm)

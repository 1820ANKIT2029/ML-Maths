# 12.3 · Data Validation · Great Expectations and TFX

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_data_validation.md) · [Lecture](../lectures/03_data_validation.md) · [Notebook](../notebooks/03_data_validation.ipynb)

### 1. The Big Picture (What & Why)

**How can a valid file still invalidate a model?**

A feed can pass type checks while reporting minutes in a field formerly measured in seconds. Data validation combines explicit contracts with comparisons against reference statistics. It should identify which records or distributions need investigation.

### 2. How It Works (Intuition & Algorithm)

~~~text
Define schema and permitted values
      |
      v
Evaluate batch rules and compare distributions
      |
      v
Quarantine violations or escalate a documented warning
~~~

| Method or check | How to use it |
|---|---|
| **Schema** | Check required columns, units and logical types. |
| **Great Expectations** | Express acceptable values, null rates and uniqueness as explicit rules. |
| **TFX and TFDV** | Review computed statistics and schema anomalies before downstream steps. |
| **Skew** | Compare training and serving features at the same processing stage. |

### 3. Visual / Diagram

![Data Validation · Great Expectations and TFX · An individual row can violate a range. A shift in the population can occur even when every row passes its own checks.](../diagrams/03_data_validation.svg)

An individual row can violate a range. A shift in the population can occur even when every row passes its own checks.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $V$ | n by k violation indicator matrix |
| $w$ | rule severity vector |
| $r$ | per-rule failure rates |
| $p,q$ | reference and incoming category proportions |
| $\tau$ | alert tolerance |

$$
V_{ij}=\mathbf1[\text{row }i\text{ fails rule }j],\qquad r=V^\top\mathbf1/n,\quad s=Vw\tag{1}
$$

Column averages measure failure rates and s prioritizes affected rows. Some checks such as uniqueness require the full batch. For normalized category histograms on a common support, half the absolute change measures the probability mass that must move.

$$
\mathrm{TV}(p,q)=\tfrac12\sum_b|p_b-q_b|,\qquad \text{flag if }\mathrm{TV}>\tau\tag{2}
$$

Choose thresholds from historical variation and consequences. Keep missing and new categories visible. Great Expectations organizes assertions into suites and validations. In TFX, TensorFlow Data Validation computes statistics, checks schemas and can compare serving and training data.

#### Worked example

Multiply **Rule failures** by **Severity**. Predict the shape of **Review priority** and compute its top-left entry.

![Rule failures times Severity gives Review priority](../diagrams/matrix/03_data_validation.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\4\end{bmatrix}=\begin{bmatrix}1\\4\\5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(4)=1$. The third row fails both checks and scores five. A critical violation can require rejection regardless of the summed score.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Alert tolerance | drift sensitivity | alert fatigue | silent changes |

**Strength.** Explicit contracts catch errors before fitting.

**Assumptions and limitations.** Distribution change alone cannot establish a performance decline.

**Time and space.** For k row rules a streaming audit takes $O(nk)$ work and $O(k)$ counters beyond histograms.

### 6. Practical Checks & Companion Notebook

**Experiment.** Implement range and completeness checks directly and compare category proportions with a reference.

**Sanity check.** Separate row violations from aggregate drift and verify that an unchanged reference has distance zero.

[Open the problem set](../notebooks/03_data_validation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is an inferred schema automatically a contract?**

<details>
<summary>Worked solution</summary>

No. Historical corruption can be learned as normal. Review inferred rules against intended semantics.

</details>

**Related topics.** [Data Collection and Ingestion](../notes/02_ingestion.md) · [Data Profiling and Reporting](../notes/16_profiling.md) · [Generalization, Capacity and Distribution Shift](../notes/48_generalization.md)

Further reading · [GX](https://docs.greatexpectations.io/docs/core/define_expectations/) · [TFDV](https://www.tensorflow.org/tfx/guide/tfdv)

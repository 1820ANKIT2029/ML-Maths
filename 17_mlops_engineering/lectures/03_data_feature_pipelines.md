# 17.3 · Data and Feature Pipelines

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_data_feature_pipelines.md) · [Lecture](../lectures/03_data_feature_pipelines.md) · [Notebook](../notebooks/03_data_feature_pipelines.ipynb)

## 1. Which facts could a model actually have known when it made a prediction?

A feature pipeline converts historical records into model inputs. A point-in-time join reconstructs the records available at each decision. Using today's corrected history can accidentally reveal future information during training.

1. Define entity keys, event times, availability times and prediction cutoffs.
2. Build features using only matching records visible within each lookback window.
3. Replay historical cutoffs and compare the result with logged serving features.

~~~text
event time       2      4      5      7
arrival          3             |      7
                               cutoff
visible at 5     yes    no, arrives later
~~~

![At time five, the second event has occurred but is still unavailable. The valid history contains only the first amount.](../diagrams/03_data_feature_pipelines.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $t_i,g_i$ | decision time and entity of example i |
| $e_j,a_j$ | event and availability times of record j |
| $h_j$ | entity associated with event j |
| $W$ | positive lookback length |
| $M$ | n decisions by m events eligibility matrix |
| $Z$ | m events by d numerical fields |

Assume events at the exact decision time are excluded. A value delivered exactly at the cutoff is available. Intersect entity, time and visibility conditions.

$$
M_{ij}=\mathbf1[g_i=h_j]\,\mathbf1[t_i-W\le e_j<t_i]\,\mathbf1[a_j\le t_i]\tag{1}
$$

Each eligible entry contributes once to the count and sum. Let $c=M\mathbf1_m$. Normalize rows with positive counts to obtain means.

$$
S=MZ,\qquad \bar Z_{i:}=S_{i:}/c_i\quad(c_i>0)\tag{2}
$$

Keep an empty-history indicator and define a fallback when the count is zero. With multiple revisions of one event, first select its latest visible revision. Fit any subsequent imputer or scaler only on training rows.

## 3. A worked example

Multiply **Visible events** by **Event values**. What shape should **Visible totals** have? Calculate its first entry before continuing.

![Visible events times Event values gives Visible totals](../diagrams/matrix/03_data_feature_pipelines.svg)

$$
\begin{bmatrix}1&0&0\\1&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}10\\90\\6\end{bmatrix}=\begin{bmatrix}10\\100\\6\end{bmatrix}\tag{3}
$$

The first entry is $(1)(10) + (0)(90) + (0)(6)=10$. The first two decisions concern the same customer at times five and eight. Their totals are ten and one hundred, with means ten and fifty. The third row belongs to another customer.

#### How can a pipeline test causality?

Change an event by a vector v and keep its metadata fixed. The change to the total for decision i is

$$
\Delta S_{i:}=M_{ij}v^\top\tag{4}
$$

If that event was unavailable, the change must vanish. This test detects a missing cutoff check even when aggregate validation scores look excellent.

## 4. Extending the model

### How does partial coverage change an average?

Let M select visible events and let R mark visible records with an observed numerical value. For one field z, replace missing values by zero in the numerator and use the observed count in the denominator.

$$
\bar z_i=\frac{\sum_j M_{ij}R_j z_j}{\sum_j M_{ij}R_j}\tag{5}
$$

Here R is an event-level availability indicator for that field. A missing value and a true zero must contribute differently to the count. Track the fraction of missing values alongside the feature.

### Which perturbations can change a feature?

Write the edit to event $j$ as $Z'=Z+e_jv^\top$, with $e_j$ the $j$th coordinate column. At fixed membership, $MZ'-MZ=(Me_j)v^\top$. For a nonempty row the corresponding change in its mean is $M_{ij}v^\top/c_i$. This tests a value edit. Changing an availability timestamp can also change $M$, and requires recomputing the denominator. For a partially observed field, a zero observed count leaves the mean undefined even if the group contains eligible events.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Lookback | historical reach | sparse evidence | stale events dominate |
| Freshness limit | accepted data age | unnecessary fallbacks | obsolete inputs |

**Strengths**

- Reconstructs prediction-time information.
- Allows direct leakage tests.

**Limitations**

- Historical availability metadata may be absent.
- Corrections and timezone errors complicate replay.

**Time and space.** The explicit teaching matrix takes $O(nm)$ space and dense aggregation $O(nmd)$ work. Production systems use keyed time indexes, rolling aggregates or range joins. A precomputed online lookup returns d values.

| Concept | How it works and what to check |
|---|---|
| **1. Source ingestion** | Record provenance, arrival time and stable record identifiers. |
| **2. Data contracts** | Specify required types, units, nullability and permitted values. |
| **3. Validation** | Check uniqueness, ranges and cross-field invariants before publishing. |
| **4. Deduplication** | Make repeated ingestion of the same event harmless. |
| **5. Event time** | Record when an event occurred independently of processing time. |
| **6. Availability time** | Keep when the record or correction became visible to the predictor. |
| **7. Entity keys** | Join only matching entities and check key cardinality. |
| **8. Window aggregation** | Define the lookback, inclusion boundaries and empty-history behavior. |
| **9. Point-in-time joins** | Reconstruct historical values using each prediction's cutoff. |
| **10. Offline feature store** | Retain versioned histories for reproducible training and backfills. |
| **11. Online feature store** | Serve recent materialized features with freshness and latency checks. |
| **12. Backfills** | Recompute affected intervals under explicit historical versions. |
| **13. Training–serving parity** | Compare offline features against values logged at prediction time. |

## 6. Engineering case and experiment

A delayed amount of 90 arrives at time seven. Recomputing old customer totals after arrival must reproduce the earlier state when preparing training examples. A separate corrected financial report may intentionally use a different cutoff.

**Lab.** Build a visibility matrix, compare it with an event-time-only join and perturb an unavailable event.

**Check.** The first correct total stays unchanged while the leaky total changes.

## 7. Problems for review

**1. Can a record be old enough yet unavailable?**

<details>
<summary>Worked solution</summary>

Yes. Publication, processing or correction can occur later.

</details>

**2. Why retain counts?**

<details>
<summary>Worked solution</summary>

A mean based on one event can be less stable than the same mean over many.

</details>

**3. What happens at the left endpoint?**

<details>
<summary>Worked solution</summary>

The stated window includes an event exactly W units before prediction.

</details>

[Open the problem set](../notebooks/03_data_feature_pipelines.ipynb) · [Pipeline Orchestration](../notes/04_pipeline_orchestration.md) · [CI/CD/CT for ML](../notes/08_ci_cd_ct.md) · [Monitoring and Observability](../notes/09_monitoring.md)

Further reading · [Feast point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) · [TensorFlow Data Validation](https://www.tensorflow.org/tfx/data_validation/get_started) · [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)

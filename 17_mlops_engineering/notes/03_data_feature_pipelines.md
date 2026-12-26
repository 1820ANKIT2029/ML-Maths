# 17.3 · Data and Feature Pipelines

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_data_feature_pipelines.md) · [Lecture](../lectures/03_data_feature_pipelines.md) · [Notebook](../notebooks/03_data_feature_pipelines.ipynb)

### 1. The Big Picture (What & Why)

**Which facts could a model actually have known when it made a prediction?**

A feature pipeline converts historical records into model inputs. A point-in-time join reconstructs the records available at each decision. Using today's corrected history can accidentally reveal future information during training.

**Real-world analogy.** A weather report dated Monday but delivered Wednesday could not have guided Tuesday's journey.

**Best used for.** Event streams, delayed transactions, customer histories and training datasets reconstructed from changing tables.

### 2. How It Works (Intuition & Algorithm)

1. Define entity keys, event times, availability times and prediction cutoffs.
2. Build features using only matching records visible within each lookback window.
3. Replay historical cutoffs and compare the result with logged serving features.

~~~text
event time       2      4      5      7
arrival          3             |      7
                               cutoff
visible at 5     yes    no, arrives later
~~~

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

### 3. Visual / Diagram

![At time five, the second event has occurred but is still unavailable. The valid history contains only the first amount.](../diagrams/03_data_feature_pipelines.svg)

At time five, the second event has occurred but is still unavailable. The valid history contains only the first amount.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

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

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Build a visibility matrix, compare it with an event-time-only join and perturb an unavailable event.

**Sanity check.** The first correct total stays unchanged while the leaky total changes.

[Open the problem set](../notebooks/03_data_feature_pipelines.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is a chronological split sufficient?**

<details>
<summary>Worked solution</summary>

No. Future information may already be present inside the feature table before splitting.

</details>

**Related topics.** [Pipeline Orchestration](../notes/04_pipeline_orchestration.md) · [CI/CD/CT for ML](../notes/08_ci_cd_ct.md) · [Monitoring and Observability](../notes/09_monitoring.md)

Further reading · [Feast point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) · [TensorFlow Data Validation](https://www.tensorflow.org/tfx/data_validation/get_started) · [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)

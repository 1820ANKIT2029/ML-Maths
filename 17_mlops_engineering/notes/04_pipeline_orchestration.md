# 17.4 · Pipeline Orchestration

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_pipeline_orchestration.md) · [Lecture](../lectures/04_pipeline_orchestration.md) · [Notebook](../notebooks/04_pipeline_orchestration.ipynb)

### 1. The Big Picture (What & Why)

**Why does making one pipeline step faster sometimes leave the finish time unchanged?**

An orchestrator schedules tasks subject to dependencies and resource limits. Independent branches can overlap. The longest chain of dependent work determines the earliest finish when enough workers are available.

**Real-world analogy.** A meal is ready when both the rice and curry are ready. Serving sooner requires shortening whichever branch finishes last.

**Best used for.** Recurring ingestion, feature construction, model training, evaluation and recovery after partial failures.

### 2. How It Works (Intuition & Algorithm)

1. Define tasks with versioned inputs and outputs in a directed acyclic graph.
2. Run ready tasks subject to capacity and record each attempt.
3. Publish only complete validated outputs and resume from safe boundaries.

~~~text
                  +--> prepare (4) --+
extract (2) ------+                 +--> train (5)
                  +--> audit   (3) --+
                      minutes
~~~

| Concept | How it works and what to check |
|---|---|
| **1. DAG** | Represent prerequisites as directed edges and reject cycles. |
| **2. Task boundaries** | Give each task a clear responsibility and observable output. |
| **3. Scheduling** | Choose calendar, event or dependency triggers appropriate to data arrival. |
| **4. Logical data interval** | Associate a run with the data interval it processes, independently of wall-clock execution. |
| **5. Dependencies** | Require validated parent outputs before starting downstream work. |
| **6. Parameterization** | Pass explicit dates, versions and resource requirements. |
| **7. Idempotency** | Make a repeated logical run produce one intended result. |
| **8. Retries** | Retry transient faults within a bounded attempt budget. |
| **9. Backoff** | Space retries to reduce repeated load on recovering services. |
| **10. Timeouts** | Bound stuck work and reclaim resources. |
| **11. Concurrency limits** | Protect shared systems with pools and per-workflow limits. |
| **12. Caching** | Reuse outputs only when all relevant inputs and transformation versions match. |
| **13. Backfills** | Replay historical intervals without overwriting unrelated partitions. |
| **14. Atomic publication** | Stage and validate an output before switching the visible reference. |
| **15. Lineage and alerts** | Record attempts, durations and output identifiers for diagnosis. |

### 3. Visual / Diagram

![Preparation and audit start together. Training waits for the slower parent, so the ideal completion time is eleven minutes.](../diagrams/04_pipeline_orchestration.svg)

Preparation and audit start together. Training waits for the slower parent, so the ideal completion time is eleven minutes.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $A$ | n by n binary adjacency matrix with parent rows and child columns |
| $f$ | n-vector of finished-task indicators |
| $d$ | positive task durations |
| $s_j,t_j$ | earliest start and finish of task j |
| $T$ | workflow completion time |

For an unfinished task j, count its parents that have not completed. A zero count makes it dependency-ready, subject to available workers and no active duplicate attempt.

$$
u=A^\top(\mathbf1-f),\qquad u_j=\sum_i A_{ij}(1-f_i)\tag{1}
$$

Traverse tasks in topological order. A root starts at zero. Every other task waits for its last parent.

$$
s_j=\max_{i:A_{ij}=1}t_i,\qquad t_j=s_j+d_j,\qquad T=\max_j t_j\tag{2}
$$

The maximum over no parents is defined as zero here. The matrix product counts missing parents, whereas the maximum recurrence computes time. Adding parent finish times would double-count parallel work.

#### Worked example

Multiply **Prerequisites by task** by **Unfinished flags**. What shape should **Outstanding counts** have? Calculate its first entry before continuing.

![Prerequisites by task times Unfinished flags gives Outstanding counts](../diagrams/matrix/04_pipeline_orchestration.svg)

$$
\begin{bmatrix}0&0&0&0\\1&0&0&0\\1&0&0&0\\0&1&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\0\\1\end{bmatrix}=\begin{bmatrix}0\\0\\0\\1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (0)(1) + (0)(0) + (0)(1)=0$. Order the rows as extract, prepare, audit and train. Extraction and audit have finished. Only preparation remains eligible among unfinished tasks. Training waits for one parent.

#### How many workers can help?

Let w be the number of identical workers and let each task occupy one worker. Total work divided by capacity and the critical path are both lower bounds.

$$
T_w\ge\max\left(T,\frac{\sum_jd_j}{w}\right)\tag{4}
$$

With one worker the example needs fourteen minutes. Two can reach eleven. Adding another worker does not shorten the longest chain.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Worker count | simultaneous tasks | queueing | contention |
| Attempt cap | fault recovery effort | fragile jobs | excess delay and load |

**Strengths**

- Exposes useful parallelism.
- Supports selective recovery.

**Limitations**

- Dependency edges do not guarantee correct data.
- Retries can duplicate effects unless publication is safe.

**Time and space.** A topological pass over n tasks and e edges takes $O(n+e)$ time and space with adjacency lists. The dense teaching representation needs $O(n^2)$ storage. Serving inference is outside this training schedule.

### 6. Practical Checks & Companion Notebook

**Experiment.** Trace readiness and compute how shortening preparation changes the finish time.

**Sanity check.** When preparation becomes faster than audit, the other branch becomes critical.

[Open the problem set](../notebooks/04_pipeline_orchestration.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Should all failures be retried?**

<details>
<summary>Worked solution</summary>

No. A missing required column usually needs a corrected input or contract. Repeating an unchanged invalid task wastes resources.

</details>

**Related topics.** [Data and Feature Pipelines](../notes/03_data_feature_pipelines.md) · [Training Infrastructure](../notes/05_training_infrastructure.md) · [CI/CD/CT for ML](../notes/08_ci_cd_ct.md)

Further reading · [Airflow core concepts](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html) · [Airflow best practices](https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html)

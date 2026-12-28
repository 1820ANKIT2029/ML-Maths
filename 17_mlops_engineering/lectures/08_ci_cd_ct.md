# 17.8 · CI/CD/CT for ML

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_ci_cd_ct.md) · [Lecture](../lectures/08_ci_cd_ct.md) · [Notebook](../notebooks/08_ci_cd_ct.ipynb)

## 1. If a new dataset arrives, should production immediately receive a new model?

Continuous integration checks changes. Continuous training produces candidate artifacts. Continuous delivery prepares tested releases, while continuous deployment can promote eligible releases automatically. Keeping these actions separate prevents a retraining signal from bypassing validation.

1. Identify changes and the downstream checks they invalidate.
2. Build or retrain a candidate using versioned inputs and test it against a baseline.
3. Promote only after all applicable gates pass and retain a rollback path.

~~~text
code change -> CI tests ----+
data change -> CT training -+--> evidence --> staged release --> production
                                     |
                               hold on failure
~~~

![CI checks implementation changes. CT can produce a candidate. CD uses release evidence to decide whether that artifact may advance.](../diagrams/08_ci_cd_ct.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $A$ | m checks by d change types dependency matrix |
| $x$ | d-vector indicating changed inputs |
| $u$ | m-vector of always-required checks |
| $s$ | m-vector of selected checks |
| $p$ | m-vector of current pass indicators |

Represent a dependency by one when a change of type j invalidates check i. Count changed dependencies and take the logical union with mandatory checks.

$$
s_i=\max(u_i,\mathbf1[(Ax)_i>0])\tag{1}
$$

A selected check without a current passing result must block release. With one denoting successful checks, count all blockers.

$$
b=s^\top(\mathbf1-p),\qquad \text{gate passes}\ \Longleftrightarrow\ b=0\tag{2}
$$

Skipped checks need a documented reason or still-valid evidence. This rule assumes a complete dependency graph and an eligible release request. An empty change set alone should not trigger deployment.

## 3. A worked example

Multiply **Check dependencies** by **Changed inputs**. What shape should **Affected counts** have? Calculate its first entry before continuing.

![Check dependencies times Changed inputs gives Affected counts](../diagrams/matrix/08_ci_cd_ct.svg)

$$
\begin{bmatrix}1&0&0\\1&1&0\\0&1&1\\1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\0\end{bmatrix}=\begin{bmatrix}0\\1\\1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (0)(1) + (0)(0)=0$. The columns mean code, data and configuration. A data change activates the last three rows. If the first row is mandatory, all four checks run.

#### How does selection affect compute?

Let c contain nonnegative execution times per test. For sequential checks, total selected work and saved work are

$$
W=c^\top s,\qquad W_{\rm saved}=c^\top(\mathbf1-s)\tag{4}
$$

Parallel runtime depends on the critical path and workers. Compute savings do not justify omitting a mandatory test.

## 4. Extending the model

### What if changes propagate over several stages?

For a directed acyclic graph on n artifacts let G have parent rows and child columns. For an initial binary vector x, each power of the transposed adjacency propagates changes one edge farther.

$$
z=\mathbf1\!\left[\left(I+G^\top+\cdots+(G^\top)^{n-1}\right)x>0\right]\tag{5}
$$

Threshold elementwise. The identity includes the original changes. A DAG has no path longer than n minus one edges. Use graph traversal for real systems to avoid dense powers and large path counts.

### Why a matrix power counts paths

Let $v_k=(G^\top)^kx$. At $k=0$, $v_0=x$ counts the initial length-zero paths from changed artifacts. If $v_k$ counts length-$k$ paths to each parent, then $(v_{k+1})_j=\sum_i G_{ij}(v_k)_i$ counts every extension to child $j$ exactly once by its last edge. Summing and thresholding gives reachability. The finite truncation at $n-1$ follows because a longer path would repeat a vertex in the DAG.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Trigger frequency | candidate generation rate | stale models | wasted retraining |
| Quality tolerance | allowed regression | noisy release blocks | unacceptable degradation |

**Strengths**

- Separates training from release authority.
- Makes invalidated checks traceable.

**Limitations**

- An incomplete dependency table can miss failures.
- Repeated selection on a frozen test set can overfit it.

**Time and space.** Computing dense test dependencies takes $O(md)$ work and storage. Scheduling selected jobs adds their execution times. This release check adds no per-prediction inference step.

| Concept | How it works and what to check |
|---|---|
| **1. Source control** | Review code, configuration, data references and infrastructure definitions. |
| **2. Unit tests** | Check deterministic feature calculations on boundary examples. |
| **3. Data tests** | Detect broken schemas, ranges and missingness before costly training. |
| **4. Integration tests** | Verify the entire path from raw input to serialized prediction. |
| **5. Reproducible builds** | Pin dependencies and preserve a build manifest. |
| **6. Continuous integration** | Run relevant checks on proposed changes and merge only eligible revisions. |
| **7. Training triggers** | Use validated new data, schedules or investigated monitoring signals. |
| **8. Continuous training** | Produce a tracked candidate with an evaluation report. |
| **9. Model validation** | Compare quality, subgroup behavior, resource use and compatibility with a baseline. |
| **10. Continuous delivery** | Prepare a tested artifact and promotion plan that may await review. |
| **11. Continuous deployment** | Automate eligible promotions only within declared policy. |
| **12. Staged verification** | Observe a limited rollout before expanding exposure. |
| **13. Rollback rehearsal** | Test restoration of a previous compatible artifact and its dependent services. |

## 6. Engineering case and experiment

A team adds fresh labels without changing application code. Its data, model and end-to-end checks must run. A failed model evaluation keeps the incumbent available even if every build step succeeded.

**Lab.** Enumerate change combinations and compare selected work against running all checks. Rehearse a failure and verify the serving alias stays unchanged.

**Check.** A mandatory check must remain selected for every change pattern.

## 7. Problems for review

**1. Why is a count of two in Ax not two identical jobs?**

<details>
<summary>Worked solution</summary>

Two changes invalidate the same check. Selecting it once is sufficient.

</details>

**2. Can a deployment use a different artifact from staging?**

<details>
<summary>Worked solution</summary>

That loses the connection between test evidence and served artifact. Revalidate any rebuilt candidate.

</details>

**3. What if an affected check has no result?**

<details>
<summary>Worked solution</summary>

Treat it as incomplete and hold release.

</details>

[Open the problem set](../notebooks/08_ci_cd_ct.ipynb) · [Data and Feature Pipelines](../notes/03_data_feature_pipelines.md) · [Model Registry and Governance](../notes/06_registry_governance.md) · [Monitoring and Observability](../notes/09_monitoring.md)

Further reading · [MLOps and continuous training](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) · [ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) · [Canary releases](https://sre.google/workbook/canarying-releases/)

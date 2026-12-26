# 17.7 · Model Deployment and Serving

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_deployment_serving.md) · [Lecture](../lectures/07_deployment_serving.md) · [Notebook](../notebooks/07_deployment_serving.ipynb)

### 1. The Big Picture (What & Why)

**How can a rollout look healthy overall while the new version is failing?**

Serving turns a trained artifact into predictions under a response deadline. A canary rollout sends a small fraction of traffic to a candidate. A single service-wide metric can dilute that candidate's failures, so compare outcomes by version and traffic slice.

**Real-world analogy.** A new checkout lane serving one shopper in twenty can be very slow while the store's overall waiting time barely moves.

**Best used for.** Online prediction, scheduled batch scoring, asynchronous jobs and gradual promotion of model versions.

### 2. How It Works (Intuition & Algorithm)

1. Package the model with its preprocessing and validate representative inputs.
2. Route eligible traffic to a control and candidate with stable assignment.
3. Inspect per-version errors, latency and quality before expanding or reverting.

~~~text
requests --> routing --> 95% control   --> control metrics
                  |
                  +--->  5% candidate --> candidate metrics
                                         compare before promotion
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Inference contract** | Specify input schema, output meaning and failure behavior. |
| **2. Packaging** | Ship model dependencies, preprocessing and class order together. |
| **3. Batch prediction** | Score a bounded dataset and publish results by partition. |
| **4. Online prediction** | Keep a ready service for latency-sensitive requests. |
| **5. Asynchronous inference** | Acknowledge long jobs and return results through a durable workflow. |
| **6. Warm-up** | Initialize artifacts and required resources before accepting traffic. |
| **7. Admission control** | Bound queues and prevent work from accumulating past its deadline. |
| **8. Batching** | Combine compatible requests while measuring queue delay. |
| **9. Stable assignment** | Keep repeated requests from one experimental unit in a consistent cohort. |
| **10. Shadow deployment** | Evaluate a copy of traffic without using candidate outputs or duplicating external effects. |
| **11. Canary rollout** | Start with a small exposure and inspect independent version metrics. |
| **12. Blue–green switching** | Maintain two environments and change routing after readiness checks. |
| **13. Controlled experiments** | Randomize comparable units to estimate user outcome changes. |
| **14. Fallback** | Define an explicit alternative for timeouts or missing features. |
| **15. Rollback** | Restore a compatible known version and verify recovery. |

### 3. Visual / Diagram

![With a 1 percent control error and 9 percent candidate error, exposing 5 percent of traffic raises overall error to just 1.4 percent.](../diagrams/07_deployment_serving.svg)

With a 1 percent control error and 9 percent candidate error, exposing 5 percent of traffic raises overall error to just 1.4 percent.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $P$ | r traffic slices by two routes with rows summing to one |
| $\lambda$ | r-vector of arrival rates |
| $E$ | r by two conditional failure probabilities |
| $a$ | arrival rates per route |
| $f$ | failure rates per unit time per route |

Multiply each arrival rate by the fraction sent to a route. Then multiply by the conditional error rate before summing failures.

$$
a=P^\top\lambda,\qquad f=(P\odot E)^\top\lambda,\qquad e_j=f_j/a_j\tag{1}
$$

For a route with positive traffic, $e_j$ is the conditional error probability. When failure rates are constant within each version and the candidate receives fraction p, the overall rate is

$$
e_{\rm mix}=(1-p)e_0+pe_1,\qquad e_{\rm mix}-e_0=p(e_1-e_0)\tag{2}
$$

The observed service-wide increase is proportional to exposure. Report version-specific rates, denominators and assignment balance. Compare like traffic before attributing changes to the release.

#### Worked example

Multiply **Routing shares** by **Requests per minute**. What shape should **Route traffic** have? Calculate its first entry before continuing.

![Routing shares times Requests per minute gives Route traffic](../diagrams/matrix/07_deployment_serving.svg)

$$
\begin{bmatrix}0.95&0.95\\0.05&0.05\end{bmatrix}\quad\times\quad\begin{bmatrix}800\\200\end{bmatrix}=\begin{bmatrix}950\\50\end{bmatrix}\tag{3}
$$

The first entry is $(0.95)(800) + (0.95)(200)=950$. The transposed routing table gives 950 control and 50 candidate requests per minute. Expected failures are 9.5 and 4.5 respectively. The candidate contributes nearly a third of all failures despite receiving only one twentieth of traffic.

#### How noisy is a small canary?

For independent binary outcomes in two randomized groups, use the large-sample standard error of the estimated difference. Here n denotes group sizes.

$$
\widehat{\mathrm{SE}}(\hat e_1-\hat e_0)=\sqrt{\hat e_1(1-\hat e_1)/n_1+\hat e_0(1-\hat e_0)/n_0}\tag{4}
$$

Rare events or tiny groups need more careful intervals. Repeated users require grouped analysis, and repeated inspection requires an appropriate monitoring design. Set safety stops separately from evidence for full promotion.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Canary share | exposure and evidence rate | few candidate observations | large failure impact |
| Request deadline | maximum response time | premature timeout | unacceptable waits |

**Strengths**

- Bounds initial exposure.
- Supports version-level diagnosis.

**Limitations**

- Small samples can hide regressions.
- Unbalanced traffic can confound comparisons.

**Time and space.** Route aggregation takes $O(rm)$ time for m versions. Assigning between two preconfigured routes costs constant time per request. Model inference and feature lookups add their own latency.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate rollout cohorts and compare aggregate error with per-version error over increasing candidate shares.

**Sanity check.** At 5 percent exposure the exact expected service-wide error is 1.4 percent. Random observations fluctuate around it.

[Open the problem set](../notebooks/07_deployment_serving.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does copying traffic to a shadow model measure the effect of acting on its predictions?**

<details>
<summary>Worked solution</summary>

No. Shadow outputs are excluded from user decisions. A controlled deployment may be necessary to measure downstream effects.

</details>

**Related topics.** [Model Registry and Governance](../notes/06_registry_governance.md) · [Model Reliability and SRE](../notes/10_reliability_sre.md) · [Cloud and Kubernetes](../notes/11_cloud_kubernetes.md)

Further reading · [Canary releases](https://sre.google/workbook/canarying-releases/) · [Handling overload](https://sre.google/sre-book/handling-overload/)

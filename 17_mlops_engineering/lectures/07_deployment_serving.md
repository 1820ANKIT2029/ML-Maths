# 17.7 · Model Deployment and Serving

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_deployment_serving.md) · [Lecture](../lectures/07_deployment_serving.md) · [Notebook](../notebooks/07_deployment_serving.ipynb)

## 1. How can a rollout look healthy overall while the new version is failing?

Serving turns a trained artifact into predictions under a response deadline. A canary rollout sends a small fraction of traffic to a candidate. A single service-wide metric can dilute that candidate's failures, so compare outcomes by version and traffic slice.

1. Package the model with its preprocessing and validate representative inputs.
2. Route eligible traffic to a control and candidate with stable assignment.
3. Inspect per-version errors, latency and quality before expanding or reverting.

~~~text
requests --> routing --> 95% control   --> control metrics
                  |
                  +--->  5% candidate --> candidate metrics
                                         compare before promotion
~~~

![With a 1 percent control error and 9 percent candidate error, exposing 5 percent of traffic raises overall error to just 1.4 percent.](../diagrams/07_deployment_serving.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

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

## 4. Extending the model

### How can traffic mix create a false regression?

Let $e_{ij}$ denote errors by slice i and version j. A fair descriptive comparison uses one common normalized traffic vector w for both versions.

$$
\Delta_{\rm std}=\sum_iw_i(e_{i1}-e_{i0})\tag{5}
$$

When every within-slice difference is zero, standardized change is zero even if the raw candidate average is higher because it received more difficult traffic. Absent overlap makes some comparisons impossible without assumptions.

### Derive uncertainty for the canary gap

Condition on positive group sizes $n_0,n_1$. For independent Bernoulli responses within each arm of rate $e_j$, the mean of $n_j$ observations has variance $n_je_j(1-e_j)/n_j^2$. With independent arms, subtracting the two sample rates adds their variances. Replacing the unknown rates by their estimates gives the stated approximate standard error. If a small group has zero observed errors, this substitution assigns its term zero even when its true rate may be positive.

## 5. Design choices and computational cost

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

## 6. Engineering case and experiment

A release adds an online feature lookup. New requests experience timeouts concentrated on the candidate. The simulation represents timeouts by binary errors and holds underlying rates fixed to isolate the effect of routing share.

**Lab.** Simulate rollout cohorts and compare aggregate error with per-version error over increasing candidate shares.

**Check.** At 5 percent exposure the exact expected service-wide error is 1.4 percent. Random observations fluctuate around it.

## 7. Problems for review

**1. What is the expected error at 20 percent exposure?**

<details>
<summary>Worked solution</summary>

2.6 percent.

</details>

**2. Why inspect denominators?**

<details>
<summary>Worked solution</summary>

One failure in ten requests carries far more uncertainty than one hundred in a thousand.

</details>

**3. Which artifact must roll back with the model?**

<details>
<summary>Worked solution</summary>

Any incompatible transformation, schema or routing policy required to reproduce the earlier behavior.

</details>

[Open the problem set](../notebooks/07_deployment_serving.ipynb) · [Model Registry and Governance](../notes/06_registry_governance.md) · [Model Reliability and SRE](../notes/10_reliability_sre.md) · [Cloud and Kubernetes](../notes/11_cloud_kubernetes.md)

Further reading · [Canary releases](https://sre.google/workbook/canarying-releases/) · [Handling overload](https://sre.google/sre-book/handling-overload/)

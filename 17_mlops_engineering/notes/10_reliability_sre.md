# 17.10 · Model Reliability and SRE

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_reliability_sre.md) · [Lecture](../lectures/10_reliability_sre.md) · [Notebook](../notebooks/10_reliability_sre.ipynb)

### 1. The Big Picture (What & Why)

**How quickly is a model service spending its reliability budget?**

Site reliability engineering (SRE) turns a user-facing expectation into a measurable service objective. An error budget describes how much failure that objective permits. Burn rate reveals when current failures threaten the budget before the reporting window ends.

**Real-world analogy.** A monthly travel allowance can look healthy today while the current spending rate would exhaust it next week.

**Best used for.** Prediction services with defined availability, latency and response-validity requirements and an incident response process.

### 2. How It Works (Intuition & Algorithm)

1. Define eligible requests and exactly what counts as a successful outcome.
2. Pool good and eligible counts over the objective window and shorter detection windows.
3. Compare sustained burn with response thresholds and investigate the affected path.

~~~text
request --> eligible? --> valid and timely? --> good or bad count
                                |
                 short and long windows --> page or investigate
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Service level indicator (SLI)** | Measure the fraction of eligible events meeting the stated condition. |
| **2. Service level objective (SLO)** | Set a target indicator over a specific reporting window. |
| **3. Service agreement** | Distinguish internal objectives from external commitments and remedies. |
| **4. Error budget** | Translate the tolerated failure fraction into an allowance of bad events. |
| **5. Burn rate** | Divide the observed bad fraction by the tolerated fraction. |
| **6. Multi-window alerting** | Combine fast detection with evidence that a problem persists. |
| **7. Latency tails** | Count requests meeting a deadline and examine high percentiles. |
| **8. Load shedding** | Reject excess work deliberately and count user impact consistently. |
| **9. Bulkheads** | Isolate pools so one busy dependency cannot exhaust all capacity. |
| **10. Circuit breakers** | Temporarily stop calls to failing dependencies and test recovery cautiously. |
| **11. Graceful degradation** | Offer a documented fallback and track its quality separately. |
| **12. Incident response** | Define severity, ownership, communications and recovery actions. |
| **13. Recovery verification** | Confirm user-facing indicators recover after mitigation. |
| **14. Post-incident review** | Record contributing conditions and assign preventive actions. |

### 3. Visual / Diagram

![With steady traffic, one hour at ten times the permitted failure rate consumes about 41.7 percent of a one-day budget.](../diagrams/10_reliability_sre.svg)

With steady traffic, one hour at ten times the permitted failure rate consumes about 41.7 percent of a one-day budget.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $s$ | target good fraction strictly between zero and one |
| $N_t,B_t$ | eligible and bad event counts in time bin t |
| $M$ | window by bin binary membership matrix |
| $r$ | bad fraction per nonempty window |
| $b$ | burn rate vector |

A successful event must satisfy every required condition. Count a late and malformed response once. For one window divide total bad events by total eligible events. In matrix form, with division taken elementwise,

$$
r=(MB)\oslash(MN),\quad \mathrm{SLI}=\mathbf1-r,\qquad b=r/(1-s)\tag{1}
$$

For a reporting period containing N eligible requests, the allowance is $(1-s)N$. For a subwindow containing $N_w$ events and burn $b_w$, its share of that allowance is

$$
f_{\rm consumed}=\frac{B_w}{(1-s)N}=b_w\frac{N_w}{N}\tag{2}
$$

Use observed counts for nonuniform traffic. Replacing the traffic fraction by elapsed time requires roughly constant throughput. At zero eligible volume mark the indicator unavailable and check telemetry health.

#### Worked example

Multiply **Window membership** by **Bad and total counts**. What shape should **Window totals** have? Calculate its first entry before continuing.

![Window membership times Bad and total counts gives Window totals](../diagrams/matrix/10_reliability_sre.svg)

$$
\begin{bmatrix}0&0&1\\1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1000\\1&1000\\8&1000\end{bmatrix}=\begin{bmatrix}8&1000\\10&3000\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (0)(1) + (1)(8)=8$. At a 99.9 percent objective the latest bin burns at eight times the budget rate. The pooled three-bin window burns at about 3.33 times. The ten bad events exceed the allowance of three for those 3,000 requests.

#### How long can sustained burn continue?

Assume a fixed period of H hours, steady traffic and no earlier spend. At constant positive burn b, solve for when the fraction spent equals one.

$$
b\,t/H=1\quad\Longrightarrow\quad t=H/b\tag{4}
$$

If $0<b<1$, the solution lies beyond the fixed reporting period, so that period ends with budget left. At ten times burn a fresh 24-hour allowance lasts 2.4 hours. A rolling window can recover as earlier bad events expire, so this is a planning estimate.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Short window | detection speed | noisy pages | slow mitigation |
| Burn threshold | alert sensitivity | alert fatigue | missed budget threats |

**Strengths**

- Relates incidents to user impact.
- Count aggregation handles unequal traffic.

**Limitations**

- A healthy latency indicator can coexist with inaccurate predictions.
- Low-volume windows have unstable rates.

**Time and space.** Prefix sums over T bins require $O(T)$ setup and space, then constant time per interval. Online counters add constant work per request for a fixed number of indicators.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate a short burst and a longer incident. Compare five-minute and thirty-minute burn before and after a recovery.

**Sanity check.** Pool counts before taking ratios. Require both windows to exceed the example threshold and inspect when the alert clears.

[Open the problem set](../notebooks/10_reliability_sre.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Are 99th percentile latencies additive across replicas?**

<details>
<summary>Worked solution</summary>

No. Aggregate compatible latency histograms or individual samples. A threshold-based SLI can instead pool good and eligible counts.

</details>

**Related topics.** [Model Deployment and Serving](../notes/07_deployment_serving.md) · [Monitoring and Observability](../notes/09_monitoring.md) · [Cloud and Kubernetes](../notes/11_cloud_kubernetes.md)

Further reading · [Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/) · [Implementing SLOs](https://sre.google/workbook/implementing-slos/)

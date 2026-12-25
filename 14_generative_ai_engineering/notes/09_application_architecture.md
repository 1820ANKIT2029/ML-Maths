# 14.9 · Generative AI Application Architecture

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_application_architecture.md) · [Lecture](../lectures/09_application_architecture.md) · [Notebook](../notebooks/09_application_architecture.ipynb)

### 1. The Big Picture (What & Why)

**Can a cheaper model route reduce average cost yet make the application slower?**

A generative application coordinates input checks, retrieval, model calls, output validation and fallback. Under load, many individually fast requests can wait behind one busy component. Architecture decisions must account for both per-request quality and shared capacity.

**Real-world analogy.** A supermarket may have a fast checkout lane, but directing every shopper there makes a long queue. Capacity and arrival patterns matter as much as scan speed.

**Best used for.** Applications with mixed request types, multiple models, strict response deadlines and measurable quality or cost requirements.

### 2. How It Works (Intuition & Algorithm)

~~~text
Verify identity and data scope before routing or retrieving
      |
      v
Allocate each request to an eligible route within a capacity budget
      |
      v
Validate results, handle overload explicitly and measure outcomes by route
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Gateway** | Authenticate requests, enforce tenant boundaries and validate input sizes before expensive work. |
| **2. Orchestration** | Make stage ordering, cancellation and terminal states explicit. |
| **3. Model routing** | Choose a model or deterministic path using task requirements, permissions and capacity. |
| **4. Retrieval layer** | Track source versions and enforce access during indexing, search and citation assembly. |
| **5. Context and state** | Keep per-request evidence separate from persistent user preferences and model instructions. |
| **6. Caching** | Key reusable outputs by scope and version, verify freshness and limit retention. |
| **7. Synchronous and asynchronous work** | Stream interactive responses and move long jobs to bounded durable queues when appropriate. |
| **8. Capacity and batching** | Measure per-route demand and trade batch efficiency against waiting time. |
| **9. Fallback and isolation** | Use explicit timeouts and circuit breakers. Preserve permissions and quality constraints on fallback paths. |
| **10. Output checks** | Validate format, evidence and intended effects before results reach other systems. |
| **11. Observability and cost** | Trace sanitized stage times, outcomes, tokens and cost per completed task. |
| **12. Release management** | Version models and prompts together, compare limited rollouts and keep a tested rollback path. |

### 3. Visual / Diagram

![Generative AI Application Architecture · Mean demand below capacity is necessary for stable service. Bursts still produce queues.](../diagrams/09_application_architecture.svg)

Mean demand below capacity is necessary for stable service. Bursts still produce queues.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $\lambda$ | r-vector of arrival rates by request type per second |
| $P$ | r by m matrix of route probabilities with row sums one |
| $S$ | r by m mean service times in seconds |
| $b$ | m-vector of worker counts |
| $C$ | r by m expected costs per request |
| $\rho$ | m-vector of offered utilization |

$$
a=P^\top\lambda,\quad d=(P\odot S)^\top\lambda,\qquad \rho=\operatorname{diag}(b)^{-1}d\tag{1}
$$

The vector a gives arrivals per route. Each arrival consumes worker-seconds, so d is worker-seconds demanded per second. Divide by available workers to obtain offered utilization. With a persistent stationary load, values above one mean work arrives faster than the route can process it without rejection.

$$
\min_P\ \lambda^\top(P\odot C)\mathbf1_m\quad\text{subject to}\quad P\mathbf1_m=\mathbf1_r,\quad P\ge0,\quad\rho\le\rho_{\max},\quad\sum_jP_{ij}Q_{ij}\ge q_i\tag{2}
$$

Here Q is the quality table, $q_i$ is a per-type minimum and $\rho_{\max}$ leaves headroom. Set forbidden route probabilities to zero. With fixed estimates this is a linear program. Compare feasible policies on development traces and then evaluate a locked policy on fresh traffic. Estimate tail delay separately.

#### Worked example

Multiply **Route probabilities transposed** by **Requests per second**. Predict the shape of **Route arrival rates** and work out its first entry.

![Route probabilities transposed times Requests per second gives Route arrival rates](../diagrams/matrix/09_application_architecture.svg)

$$
\begin{bmatrix}0.9&0.3\\0.1&0.7\end{bmatrix}\quad\times\quad\begin{bmatrix}8\\2\end{bmatrix}=\begin{bmatrix}7.8\\2.2\end{bmatrix}\tag{3}
$$

The first entry is $(0.9)(8) + (0.3)(2)=7.8$. Of ten requests per second, 7.8 reach the fast route and 2.2 the deep route. With one worker each and service times of 0.1 and 0.4 seconds, offered utilization is 0.78 and 0.88. The slower route is busier despite fewer arrivals.

#### Why does delay rise sharply near saturation?

For a single first-come first-served worker with Poisson arrivals at rate a and independent exponential service at rate mu, equilibrium requires $a<\mu$. Adjacent occupancy probabilities have ratio $\rho=a/\mu$. Summing the geometric series gives mean occupancy and then mean response time by Little's law.

$$
\Pr(N=k)=(1-\rho)\rho^k,\qquad \mathbb E[N]=\frac{\rho}{1-\rho},\qquad \mathbb E[T]=\frac{\mathbb E[N]}a=\frac1{\mu-a}\tag{4}
$$

N counts all jobs including the one in service. With service capacity ten per second, raising arrivals from eight to nine doubles mean time from half a second to one second. Variable generation length or bursty arrivals can violate this simple model.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Utilization ceiling | capacity reserve | costly idle capacity | long queues during bursts |
| Admission limit | maximum waiting work | unnecessary rejections | requests expire in line |

**Strengths**

- Makes service and quality constraints explicit.
- Allows inexpensive paths for routine work.

**Limitations**

- Traffic mix and service times can drift.
- Average utilization cannot certify a tail-latency target.

**Time and space.** Evaluating a fixed table costs $O(rm)$ time and space. Sampling one route by scanning a row costs $O(m)$ time. Model inference, retrieval and queuing add route-dependent costs.

### 6. Practical Checks & Companion Notebook

**Experiment.** Enumerate policies for two single-worker routes, choose the cheapest feasible one and simulate chronological arrivals with bursts.

**Sanity check.** Check conservation of arrivals and both quality constraints. Compare tail latency at the same mean load for steady and bursty arrivals.

[Open the problem set](../notebooks/09_application_architecture.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a cached answer be reused whenever the question string matches?**

<details>
<summary>Worked solution</summary>

No. Check the caller's current permissions, resource scope, applicable source version and response policy. Invalidate stale entries and avoid sharing private responses across incompatible contexts.

</details>

**Related topics.** [LLM API Engineering](../notes/02_llm_api_engineering.md) · [Retrieval-Augmented Generation](../notes/05_rag.md) · [Generative AI Evaluation](../notes/08_generative_evaluation.md)

Further reading · [Google SRE · Handling overload](https://sre.google/sre-book/handling-overload/) · [Google SRE · Addressing cascading failures](https://sre.google/sre-book/addressing-cascading-failures/) · [OWASP · Prompt injection](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)

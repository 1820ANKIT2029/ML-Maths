# 14.2 · LLM API Engineering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_llm_api_engineering.md) · [Lecture](../lectures/02_llm_api_engineering.md) · [Notebook](../notebooks/02_llm_api_engineering.ipynb)

## 1. How many attempts should an application make when a model request fails?

An API client translates a user request into a bounded interaction with a service. It must distinguish a useful response from a failed or incomplete one, limit total waiting time and account for repeated work.

![LLM API Engineering · A timeout can leave the remote outcome unknown. Reconcile any side effect before retrying.](../diagrams/02_llm_api_engineering.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $p,q$ | independent success and retryable failure probabilities with q equal to one minus p |
| $K$ | maximum attempts including the first |
| $N$ | random attempt count |
| $U$ | n by 2 matrix of input and output token totals |
| $c$ | two unit prices per token |
| $b$ | n-vector of estimated costs |

$$
\Pr(\text{success by }K)=1-q^K,\qquad \mathbb E[N]=\sum_{j=1}^K\Pr(N\ge j)=\sum_{j=0}^{K-1}q^j=\frac{1-q^K}{p}\tag{1}
$$

The jth attempt occurs only after all previous attempts fail. Sum those reach probabilities to count expected calls. Assume independent, identically distributed outcomes, positive p and no earlier deadline. If p is zero, every request consumes K attempts. Real outages may correlate failures.

$$
b=Uc,\qquad \mathbb E[\text{cost}]=c_{\rm attempt}\mathbb E[N]\tag{2}
$$

The second expression assumes a fixed charge per attempt, denoted $c_{\rm attempt}$. For real accounting sum actual billable token counts across attempts and use the first expression. Choose the smallest K meeting the reliability target under latency and cost constraints. Deadline exhaustion and permanent failures should stop the loop earlier.

## 3. A worked example

Multiply **Billable token counts** by **Credits per token**. Predict the shape of **Cost in credits** and work out its first entry.

![Billable token counts times Credits per token gives Cost in credits](../diagrams/matrix/02_llm_api_engineering.svg)

$$
\begin{bmatrix}100&20\\250&10\\40&30\end{bmatrix}\quad\times\quad\begin{bmatrix}0.01\\0.03\end{bmatrix}=\begin{bmatrix}1.6\\2.8\\1.3\end{bmatrix}\tag{3}
$$

The first entry is $(100)(0.01) + (20)(0.03)=1.6$. These are fictional rates. The first request costs 1.6 credits. The second consumes fewer output tokens yet costs 2.8 because its prompt is longer.

## 4. What retry cap reaches a reliability target?

For independent retryable failures with probability q between zero and one, require failure probability at most delta. Logging both sides reverses the inequality when dividing by negative log q.

$$
q^K\le\delta\quad\Longrightarrow\quad K\ge\left\lceil\frac{\log\delta}{\log q}\right\rceil\tag{4}
$$

If q is 0.2 and delta is 0.01, three attempts suffice. A shared outage probability above one percent can make the goal unreachable by retries alone.

### What is the expected waiting time with exponential backoff?

After failed attempt j, let the delay be uniform between zero and $b_j=\min(b_{\max},b_0 2^{j-1})$. There is no wait after the last attempt. Let a be constant attempt time.

$$
\mathbb E[T]=a\mathbb E[N]+\frac12\sum_{j=1}^{K-1}q^j b_j\tag{5}
$$

The wait is paid only if the first j attempts all fail. A hard deadline truncates this expression and can remove later attempts altogether.

**Is receiving the first streamed token a successful completion?**

No. Track first-token latency separately and require a valid terminal status and a complete validated payload before accepting the answer.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Attempt cap | maximum calls per request | gives up on transient faults | amplifies load during outages |
| End-to-end deadline | user waiting time | rejects slow successes | ties up resources |

**Strengths**

- Makes reliability and cost measurable.
- Controlled retries recover some transient failures.

**Limitations**

- Correlated faults weaken the geometric model.
- Partial responses may be unusable even if transport succeeds.

**Time and space.** No training is involved. With K attempts, the client performs at most K calls plus linear parsing work in response bytes. Buffering a complete response takes space proportional to its size.

| Concept | How it works and what to check |
|---|---|
| **1. Request contract** | Specify model version, input content, generation controls, expected schema and request identifier. |
| **2. Credential handling** | Keep credentials in a server-side secret store, restrict access and exclude secrets from logs. |
| **3. Token budgeting** | Reserve room for completion, instructions and tool results before sending context. |
| **4. Structured outputs** | Validate required fields, types and application invariants. A valid shape does not imply true content. |
| **5. Streaming** | Assemble ordered events, support cancellation and check the final status before committing a result. |
| **6. Timeouts** | Bound connection and response waits inside a total deadline that includes retry delays. |
| **7. Retry policy** | Retry eligible temporary failures with capped exponential backoff and jitter. Respect service guidance and the remaining deadline. |
| **8. Idempotency** | Use supported deduplication mechanisms and reconcile unknown outcomes for actions with consequences. |
| **9. Rate limits** | Coordinate request and token budgets across workers. Use bounded queues and backpressure. |
| **10. Usage and observability** | Record sanitized request IDs, model version, billable usage, failure category and latency percentiles. |

## 6. Experiment

### Engineering case

A summarizer starts streaming and then times out. Mark the partial text as incomplete and retain the original request ID. A retry may be acceptable for a read-only summary. If a separate tool also creates a ticket, look up that action's status before permitting a second write. Track time to first token, time to valid completion and cost across every attempt.

### Lab

Compare the geometric model to a local mock service with independent failures and with persistent outages. Add a deadline and jittered waits.

Verify the success curve for independent attempts against theory and inspect how persistent outages change the result. No credentials or network calls are needed.

## 7. Problems for review

**1. What should happen after a malformed request?**

<details>
<summary>Worked solution</summary>

Classify it as a nonretryable input failure, repair the request or report a useful error. Repeating the unchanged request wastes capacity.

</details>

**2. If all requests during an outage fail together, does a larger K guarantee the target?**

<details>
<summary>Worked solution</summary>

No. The overall failure probability is bounded below by the probability of a persistent outage.

</details>

[Open the problem set](../notebooks/02_llm_api_engineering.ipynb) · [Generative AI Foundations](../notes/01_foundations.md) · [AI Agents and Workflows](../notes/06_agents_workflows.md) · [Generative AI Application Architecture](../notes/09_application_architecture.md)

Further reading · [AWS Builders’ Library · Timeouts, retries and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) · [Structured outputs and schemas](https://json-schema.org/understanding-json-schema/) · [Google SRE · Addressing cascading failures](https://sre.google/sre-book/addressing-cascading-failures/)

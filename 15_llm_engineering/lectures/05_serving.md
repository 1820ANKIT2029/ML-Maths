# 15.5 · Serving and Deployment

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_serving.md) · [Lecture](../lectures/05_serving.md) · [Notebook](../notebooks/05_serving.ipynb)

## 1. Why can a server generate more tokens per second while users wait longer?

A serving system schedules many requests on shared hardware. Batching can improve device utilization, but waiting for a batch and sharing limited memory can delay individual answers. A useful objective counts responses that satisfy a stated service target.

1. Validate requests and estimate their token and cache budgets.
2. Admit a feasible group and update its active members after each iteration.
3. Release finished slots and record completion, latency and rejection outcomes.

~~~text
Iteration             1    2    3    4    5
request A             x    x    x    x    -
request B             x    -    -    -    -
request C             -    x    x    -    -
request D             -    -    -    x    x

x = active decode slot      - = absent or finished
C takes B's slot. D takes C's slot. Capacity is two.
~~~

![Serving and Deployment · Short requests can leave before a long neighbor finishes. A rolling schedule can immediately reuse the slot.](../diagrams/05_serving.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $A$ | n requests by T iterations binary activity matrix |
| $\ell$ | n-vector of required output lengths |
| $b$ | maximum simultaneous decode slots |
| $c$ | T-vector of occupied slots |
| $U$ | slot utilization |
| $D_i$ | response deadline duration for request i |

$$
A\mathbf1_T=\ell,\qquad c=A^\top\mathbf1_n,\quad c_t\le b,\qquad U=\frac{\mathbf1_n^\top A\mathbf1_T}{bT}\tag{1}
$$

In a simplified decode-only model every active request emits one token per iteration. Summing across time recovers its output length. Summing across requests gives occupancy. Fixed batches hold idle slots until their longest member finishes. Continuous batching can fill them with waiting work.

$$
G=\frac1H\sum_{i=1}^n\mathbf1[\text{valid completion}_i]\mathbf1[f_i-a_i\le D_i],\qquad T\ge\max\left(\max_i\ell_i,\left\lceil\frac{\sum_i\ell_i}b\right\rceil\right)\tag{2}
$$

G is timely completions per measurement interval of duration H, with arrival $a_i$ and finish $f_i$. Count dropped requests as unsuccessful and report their rate. The lower bound assumes all jobs are released together. One job cannot advance more than once per iteration, and total service cannot exceed b tokens per iteration. Real iteration lengths vary with the batch and context.

## 3. A worked example

Multiply **Request activity** by **Time sum**. Predict the shape of **Output lengths** and work out its first entry.

![Request activity times Time sum gives Output lengths](../diagrams/matrix/05_serving.svg)

$$
\begin{bmatrix}1&1&1&0\\1&0&0&0\\0&1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\\1\end{bmatrix}=\begin{bmatrix}3\\1\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1) + (1)(1) + (0)(1)=3$. Seven tokens occupy eight possible slots for two workers over four iterations. Utilization is 87.5 percent. The column totals are two, two, two and one.

## 4. How much time is lost to padding inside fixed groups?

For a fixed batch of b requests with output lengths $\ell_i$, its final iteration is determined by the maximum length. Compare available slots with useful output.

$$
W_{\rm idle}=b\max_i\ell_i-\sum_i\ell_i,\qquad U_{\rm fixed}=\frac{\sum_i\ell_i}{b\max_i\ell_i}\tag{4}
$$

A batch with lengths one, one, one and nine emits 12 tokens in 36 available slots. Sorting by expected length reduces mismatch when estimates are accurate, but can delay older jobs.

### How does cache memory constrain admission?

Let M be usable device bytes after weights, workspace and a reserve. With B slots per cache block and k bytes per cached token, request i reserves $L_i$ positions including planned growth. Assume no shared pages.

$$
\sum_{i\in\mathrm{active}}\left\lceil L_i/B\right\rceil\le\left\lfloor M/(Bk)\right\rfloor\tag{5}
$$

A slot may be free while no additional cache block fits. Count cache blocks on the relevant device and refresh the estimate as requests finish.

**Can average latency certify a service that promises a 95th percentile deadline?**

No. Report the percentile from request-level data, the number of observations and the fraction rejected. Averages can conceal a long tail.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Maximum active sequences | parallel work | underused hardware | memory pressure or long steps |
| Queue deadline | time waiting for service | unnecessary rejection | expired work crowds the queue |

**Strengths**

- Rolling admission reuses released capacity.
- Explicit service goals connect capacity to user experience.

**Limitations**

- Long requests can monopolize memory.
- An idealized slot model omits prompt work, contention and variable iteration times.

**Time and space.** A slot scan costs $O(b)$ per iteration and $O(n+b)$ state for a first-in first-out queue with completion records. The dense activity matrix uses $O(nT)$ space for analysis only. Model execution adds separate compute and KV memory.

| Concept | How it works and what to check |
|---|---|
| **1. Artifact packaging** | Pin model, tokenizer, adapters, prompt template and runtime configuration as one tested release. |
| **2. Runtime selection** | Evaluate compatible inference engines on target hardware with identical sampling and workload settings. |
| **3. Request gateway** | Check identity, size limits and allowed options before scheduling expensive computation. |
| **4. Model loading and warm-up** | Load weights and initialize kernels before marking a replica ready. |
| **5. Static and dynamic batching** | Group arrivals up to a batch limit or time budget and account for waiting. |
| **6. Continuous batching** | Replace finished decode requests between iterations when slots and memory are available. |
| **7. Chunked prefill** | Break long prompts into pieces so they can share scheduling opportunities with decoding. |
| **8. Prefill and decode separation** | Use separate resource pools only when reduced interference justifies transferring caches. |
| **9. Admission control** | Reserve capacity for live caches, output growth and temporary work before accepting new requests. |
| **10. Scheduling fairness** | Compare first-in first-out, priority and age-aware queues across short and long jobs. |
| **11. Replication and routing** | Distribute requests by available capacity and compatible model or prefix state. |
| **12. Autoscaling** | Use queue delays, backlog and service rate while allowing for replica startup time. |
| **13. Streaming and cancellation** | Propagate client cancellations and release buffers, slots and KV pages promptly. |
| **14. Observability** | Measure queue time, TTFT, inter-token latency, rejection rate and timely completions separately. |
| **15. Safe rollout** | Compare shadow or canary traffic under a declared rollback rule before widening deployment. |

## 6. Experiment

### Engineering case

A fixed batch contains three short answers and one very long answer. After the short requests finish, reserved slots sit idle until the long request exits. Continuous admission can use those slots. Real servers must still account for prompt work, memory limits and fairness to older requests.

### Lab

Compare fixed and continuous admission using identical jobs in a discrete-event decode simulation. Inspect throughput, wait and deadline success.

Each job must receive exactly its requested number of tokens. No iteration can exceed capacity. The simulator measures idealized ticks. GPU latency requires a hardware benchmark.

## 7. Problems for review

**1. What if the queue is empty when a slot becomes free?**

<details>
<summary>Worked solution</summary>

A rolling scheduler cannot create useful work. When arrivals are sparse both policies may generate identical traces.

</details>

**2. Increase the number of slots. Is elapsed time guaranteed to improve on a real accelerator?**

<details>
<summary>Worked solution</summary>

No. More concurrent requests can lengthen each iteration, increase cache pressure or force slower kernels. Benchmark with representative input and output lengths.

</details>

[Open the problem set](../notebooks/05_serving.ipynb) · [Inference Engineering](../notes/04_inference.md) · [LLM Optimization](../notes/06_optimization.md) · [Evaluation and Reliability](../notes/07_evaluation.md)

Further reading · [PagedAttention](https://arxiv.org/abs/2309.06180) · [DistServe · Prefill and decoding](https://arxiv.org/abs/2401.09670) · [Google SRE · Handling overload](https://sre.google/sre-book/handling-overload/) · [Google SRE · Addressing cascading failures](https://sre.google/sre-book/addressing-cascading-failures/)

# 15.4 · Inference Engineering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_inference.md) · [Lecture](../lectures/04_inference.md) · [Notebook](../notebooks/04_inference.ipynb)

### 1. The Big Picture (What & Why)

**Why can a model start answering quickly and then generate slowly?**

Inference has two main phases. Prefill processes many prompt tokens together and creates a key–value cache. Decode extends that cache one position at a time. Each new token depends on a choice made at the previous position.

**Real-world analogy.** Index a book before answering a series of questions. The initial index takes time to build. Reusing it avoids reading the whole book again, but each lookup still has a cost.

**Best used for.** Interactive completion, serving long documents and workloads where response time, memory and output distribution all matter.

### 2. How It Works (Intuition & Algorithm)

1. Prefill the prompt and sample the first output token.
2. Append the new token's keys and values to each layer's cache.
3. Attend to cached positions and repeat until a stop condition.

~~~text
request arrives    first token       second      last
       |                 |              |          |
       +---- TTFT -------+---- gap 1 ---+-- gap 2 -+
       |   queue,        |<------ decode gaps ---->|
       |   prefill       |                         |
       +----------- end-to-end latency ------------+

TPOT = mean of the gaps after the first token
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Prefill** | Process the prompt, compute its caches and obtain logits for the first generated token. |
| **2. Decode** | Use the latest sampled token to extend the prefix and produce the next distribution. |
| **3. KV cache** | Reuse prior layer keys and values as long as the computational prefix is identical. |
| **4. Time to first token (TTFT)** | Include queueing, prompt processing and delivery of the first token for an end-to-end measurement. |
| **5. Time per output token (TPOT)** | Specify whether the initial token is excluded. Average only observed gaps in this lesson. |
| **6. Throughput** | Count completed output tokens over wall time and distinguish per-user from aggregate throughput. |
| **7. Greedy and beam search** | Choose the largest local logit or maintain multiple scored prefixes. Document stopping and length conventions. |
| **8. Temperature and top-k** | Rescale logits and optionally retain only the k highest scores before sampling. |
| **9. Nucleus sampling** | Keep the shortest descending probability prefix reaching the requested mass and renormalize. |
| **10. Constrained decoding** | Limit allowed next tokens using a grammar or schema while separately checking meaning. |
| **11. PagedAttention** | Address logical KV blocks through a mapping to physical pages to limit allocation waste. |
| **12. Prefix reuse** | Reuse exact compatible prefix states within authorized cache scope and matching model versions. |
| **13. Speculative decoding** | Verify a cheaper model's draft with the target and use probability correction on rejection. |
| **14. Continuous batching** | Admit new requests between iterations when capacity becomes free. |
| **15. Stopping and cancellation** | Stop on a valid end token, budget or cancellation and reclaim the associated cache. |

### 3. Visual / Diagram

![Inference Engineering · Time to first token includes waiting and prefill. Later gaps measure delivery of the remaining tokens.](../diagrams/04_inference.svg)

Time to first token includes waiting and prefill. Later gaps measure delivery of the remaining tokens.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $K_t,V_t$ | t by h cached keys and values in a single head |
| $q_t$ | one by h current query |
| $L,H_{kv}$ | number of layers and key–value heads |
| $b$ | bytes per stored scalar |
| $T_i$ | cached positions for request i |
| $m$ | number of generated tokens |

$$
K_t=\begin{bmatrix}K_{t-1}\\ k_t\end{bmatrix},\quad V_t=\begin{bmatrix}V_{t-1}\\ v_t\end{bmatrix},\qquad o_t=\operatorname{softmax}(q_t K_t^\top/\sqrt h)V_t\tag{1}
$$

The new row vectors $k_t,v_t$ are projections at the current position. Causal attention fixes earlier layer states when later tokens arrive, so the stored projections remain valid under unchanged weights, positions and context. The output vector $o_t$ combines all visible values. Count both keys and values at every layer.

$$
M_{\rm KV}=2LH_{kv}hb\sum_i T_i,\qquad T_{\rm total}=\mathrm{TTFT}+(m-1)\mathrm{TPOT}\tag{2}
$$

The memory formula counts raw bytes for unshared, unpadded caches. TTFT measures request arrival to first output. For m greater than one, TPOT here is mean inter-token time after that first token. For one token there are no gaps. The latency identity measures time to the final token.

#### Worked example

Multiply **Last-query attention** by **Cached values**. Predict the shape of **Head output** and work out its first entry.

![Last-query attention times Cached values gives Head output](../diagrams/matrix/04_inference.svg)

$$
\begin{bmatrix}0.1&0.3&0.6\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&2\\2&1\end{bmatrix}=\begin{bmatrix}1.3&1.2\end{bmatrix}\tag{3}
$$

The first entry is $(0.1)(1) + (0.3)(0) + (0.6)(2)=1.3$. A single attention row reads three stored vectors. The result is (1.3,1.2). Earlier query rows do not need to be evaluated again for this prediction.

#### How does speculative sampling keep the target distribution?

Let a draft model propose token i from q. For positive proposal probability accept with probability $\min(1,p_i/q_i)$ where p is the target law. Accepted mass is the smaller probability. On rejection draw from normalized positive residuals.

$$
a_i=\min(p_i,q_i),\qquad r_i=\frac{(p_i-q_i)_+}{1-\sum_j a_j},\qquad a_i+(1-\sum_j a_j)r_i=p_i\tag{4}
$$

Positive part means the maximum with zero. When the distributions coincide there is no rejection. For longer drafts verify in prefix order and discard the suffix after the first rejection. Exactness assumes consistent target decoding distributions.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| KV page size | allocation granularity | large block tables | unused slots in final blocks |
| Draft length | proposals per verification pass | few amortized tokens | wasted work after rejection |

**Strengths**

- Cache reuse avoids repeated projections.
- Speculative verification can emit several tokens per target pass.

**Limitations**

- Long histories consume bandwidth and memory.
- Draft overhead can outweigh verification savings.

**Time and space.** For one head, prompt attention costs $O(T^2h)$ work. A cached next query costs $O(Th)$ with $O(Th)$ key and value storage. Projection and feed-forward work are additional.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare cached attention with a full causal pass. Estimate page waste and simulate one-token speculative rejection sampling.

**Sanity check.** Cached and full results should agree. Check that proposal acceptance plus corrected residual sampling reproduces the target probabilities, including the low-probability tail.

[Open the problem set](../notebooks/04_inference.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does caching remove dependence on the prompt length?**

<details>
<summary>Worked solution</summary>

No. Every exact dense query still reads prior keys and values, and the cache itself grows with the history.

</details>

**Related topics.** [LLM Architecture](../notes/01_architecture.md) · [Serving and Deployment](../notes/05_serving.md) · [LLM Optimization](../notes/06_optimization.md)

Further reading · [Grouped-query attention](https://arxiv.org/abs/2305.13245) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [Speculative decoding](https://arxiv.org/abs/2211.17192) · [DistServe · Prefill and decoding](https://arxiv.org/abs/2401.09670)

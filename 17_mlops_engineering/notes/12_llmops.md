# 17.12 · LLMOps and GenAI Operations

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/12_llmops.md) · [Lecture](../lectures/12_llmops.md) · [Notebook](../notebooks/12_llmops.ipynb)

### 1. The Big Picture (What & Why)

**Which part of a generative application changed when answer quality fell?**

LLMOps manages the complete path from a request to a verified response. The same model can produce different answers after a prompt edit, an index refresh or a tool change. Store the versions and evaluate each stage so that failures can be localized.

**Real-world analogy.** An editor checks which reference book a writer used, which passages were cited and whether the final answer followed the brief. A good source does not guarantee a faithful summary.

**Best used for.** Retrieval-augmented assistants, structured extraction, model routing and tool workflows with budget, evidence and access requirements.

### 2. How It Works (Intuition & Algorithm)

1. Record the model, prompt, index, retrieval policy and tool versions as one release.
2. Replay matched cases and measure retrieval, answer support, abstention and usage separately.
3. Enforce mandatory controls and compare feasible versions on held-out tasks before rollout.

~~~text
request -> scope check -> retrieval -> prompt + model -> response
               |             |               |             |
            policy       evidence IDs    usage log     verification
               +-------------+---------------+-------------+
                              versioned trace
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Release manifest** | Bind the model, tokenizer, template, index and tool policy to one reproducible release. |
| **2. Prompt registry** | Version instructions and demonstrations with ownership and test history. |
| **3. Model routing** | Select a permitted model by capability, quality and cost constraints. |
| **4. Generation settings** | Record temperature, sampling controls, stopping rules and output limits. |
| **5. Corpus lineage** | Retain source versions, effective dates, deletion status and access scope. |
| **6. Chunking and indexing** | Track segmentation rules, embedding versions and index refreshes. |
| **7. Retrieval evaluation** | Measure necessary evidence found within a fixed retrieval depth. |
| **8. Context assembly** | Respect the token budget and preserve sources for each included passage. |
| **9. Groundedness** | Check whether retrieved evidence supports each substantive claim. |
| **10. Factual accuracy** | Check truth independently of whether a retrieved passage makes the claim. |
| **11. Abstention** | Measure both justified deferrals and incorrectly declined answerable requests. |
| **12. Structured output** | Validate required fields, types, units and domain constraints. |
| **13. Tool governance** | Validate arguments and permissions before an external effect and require any necessary approvals. |
| **14. Untrusted content** | Keep retrieved instructions separate from trusted application decisions. |
| **15. Caching** | Scope reuse to authorized callers, compatible versions and current source permissions. |
| **16. Tracing and privacy** | Minimize logged content and retain stage-level IDs, timings and reason codes. |
| **17. Evaluation sets** | Hold out source families and maintain independently reviewed reference answers. |
| **18. Human and model judges** | Check grader agreement against human judgments and test sensitivity to ordering. |
| **19. Cost and rollout** | Track token spend, latency tails and cost per successful outcome during staged deployment. |

### 3. Visual / Diagram

![A versioned trace connects the retrieved evidence, generation settings and verification decision for one answer.](../diagrams/12_llmops.svg)

A versioned trace connects the retrieved evidence, generation settings and verification decision for one answer.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $E$ | claims by passages binary support matrix |
| $z$ | indicator vector for passages actually supplied |
| $m$ | number of checkable claims |
| $H$ | requests by two table of billable input and output tokens |
| $c$ | two-vector of prices per thousand tokens |
| $s$ | binary indicators of verified task success |

Mark a claim supported when at least one supplied passage independently supports it. The matrix product counts supporting passages. Threshold the counts before averaging so duplicate citations do not earn double credit.

$$
u=\mathbf1[Ez>0],\qquad F=\mathbf1^\top u/m\tag{1}
$$

F is claim-level support for an answer with positive m. Evidence chains requiring multiple passages need a joint check. Grade abstentions separately. For a set of requests, compute costs and divide total spend by verified successes.

$$
b=Hc/1000,\qquad C_{\rm success}=\frac{\mathbf1^\top b}{\mathbf1^\top s}\tag{2}
$$

Include failed attempts in spend. When no task succeeds, report the count and cost separately. Retain mandatory requirements for access, latency and minimum coverage before comparing costs.

#### Worked example

Multiply **Claim support** by **Included passages**. What shape should **Evidence counts** have? Calculate its first entry before continuing.

![Claim support times Included passages gives Evidence counts](../diagrams/matrix/12_llmops.svg)

$$
\begin{bmatrix}1&0&0\\1&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\0\end{bmatrix}=\begin{bmatrix}1\\2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(1) + (0)(0)=1$. The first claim has one supporting passage, the second has two and the third has none. Two of three claims are supported. Averaging the raw counts would misleadingly give one.

#### When can a cheaper answer cost more per successful task?

Let c be average cost per request and p a positive probability of verified success. Across a large representative sample the ratio of total cost to successful tasks approaches

$$
C_{\rm success}=c/p\tag{4}
$$

A route costing 0.03 units with 50 percent success costs 0.06 per success. A 0.04 route at 80 percent success costs 0.05. Compare coverage and task mix before selecting.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Retrieval depth | evidence breadth | missing sources | distracting context |
| Output cap | available answer tokens | truncated answers | higher cost and latency |
| Support threshold | release requirement | unverified claims | unnecessary refusals |

**Strengths**

- Localizes regressions to individual components.
- Connects spending to successful outcomes.

**Limitations**

- Support labels require careful review.
- Generations can vary even when prompts are fixed.

**Time and space.** A dense support check over m claims and k passages takes $O(mk)$ work and space after labels exist. Token accounting is linear in requests. Retrieval, generation and judging add separate model-dependent costs.

### 6. Practical Checks & Companion Notebook

**Experiment.** Replay fixed synthetic evaluation traces for two release candidates and compare retrieval, support, validated success and cost.

**Sanity check.** An unsupported answer must remain distinguishable from a missing passage, an incorrect answer and a deliberate deferral.

[Open the problem set](../notebooks/12_llmops.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is a high grader score sufficient for permission to use a tool?**

<details>
<summary>Worked solution</summary>

No. The application must verify caller, scope, arguments and approval independently of language model judgments.

</details>

**Related topics.** [Model Registry and Governance](../notes/06_registry_governance.md) · [CI/CD/CT for ML](../notes/08_ci_cd_ct.md) · [Monitoring and Observability](../notes/09_monitoring.md)

Further reading · [Retrieval-augmented generation](https://arxiv.org/abs/2005.11401) · [RAGAS](https://arxiv.org/abs/2309.15217) · [OWASP · Prompt injection prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html) · [Model judges](https://arxiv.org/abs/2306.05685)

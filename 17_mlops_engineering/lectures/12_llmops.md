# 17.12 · LLMOps and GenAI Operations

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/12_llmops.md) · [Lecture](../lectures/12_llmops.md) · [Notebook](../notebooks/12_llmops.ipynb)

## 1. Which part of a generative application changed when answer quality fell?

LLMOps manages the complete path from a request to a verified response. The same model can produce different answers after a prompt edit, an index refresh or a tool change. Store the versions and evaluate each stage so that failures can be localized.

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

![A versioned trace connects the retrieved evidence, generation settings and verification decision for one answer.](../diagrams/12_llmops.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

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

## 4. Extending the model

### When does success factor into retrieval and generation?

Let R be the event that all necessary evidence was retrieved and S the event of a verified supported answer. Partition cases by retrieval outcome.

$$
\Pr(S)=\Pr(S\mid R)\Pr(R)+\Pr(S\mid R^c)\Pr(R^c)\tag{5}
$$

If the definition of S requires every necessary source, the second term is zero. Diagnose whether losses come from missing sources or failure to use adequate evidence. When measuring correctness alone, an unsupported guess can be correct and the second term need not vanish.

### Why failed requests still count

For iid pairs of request cost $B_i$ and success indicator $S_i$ with finite mean cost $c$ and success rate $p>0$, divide numerator and denominator by the sample size. The law of large numbers gives $\bar B\to c$ and $\bar S\to p$, so their ratio tends to $c/p$. Cost can depend on success within a request. The ratio is undefined for a batch with no successes and is generally different from the mean cost among successes. In the retrieval partition, use joint probabilities directly whenever a conditioning event has probability zero.

## 5. Design choices and computational cost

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

## 6. Engineering case and experiment

A support assistant changes its index and prompt between releases. The lab uses recorded outcomes and fictional token prices. Each case requires one specific source. The inclusion indicator records sufficient evidence, while separate labels describe whether the answer used that evidence and whether it was correct. The exercise makes no model or network calls.

**Lab.** Replay fixed synthetic evaluation traces for two release candidates and compare retrieval, support, validated success and cost.

**Check.** An unsupported answer must remain distinguishable from a missing passage, an incorrect answer and a deliberate deferral.

## 7. Problems for review

**1. How should a no-claim refusal be scored?**

<details>
<summary>Worked solution</summary>

Evaluate whether abstention was justified and report coverage separately.

</details>

**2. What does perfect support fail to establish?**

<details>
<summary>Worked solution</summary>

The source can be inaccurate, outdated or incomplete.

</details>

**3. How can prompt and index effects be separated?**

<details>
<summary>Worked solution</summary>

Replay the same cases under both prompt versions crossed with both index versions, changing one component at a time.

</details>

[Open the problem set](../notebooks/12_llmops.ipynb) · [Model Registry and Governance](../notes/06_registry_governance.md) · [CI/CD/CT for ML](../notes/08_ci_cd_ct.md) · [Monitoring and Observability](../notes/09_monitoring.md)

Further reading · [Retrieval-augmented generation](https://arxiv.org/abs/2005.11401) · [RAGAS](https://arxiv.org/abs/2309.15217) · [OWASP · Prompt injection prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html) · [Model judges](https://arxiv.org/abs/2306.05685)

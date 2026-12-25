# 14.6 · AI Agents and Workflows

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_agents_workflows.md) · [Lecture](../lectures/06_agents_workflows.md) · [Notebook](../notebooks/06_agents_workflows.ipynb)

### 1. The Big Picture (What & Why)

**When is a sequence of model and tool calls worth the extra cost?**

A workflow follows a predefined route. An agent chooses from allowed actions after observing intermediate results. Adaptive decisions help when the next useful step depends on what a tool discovers, but each step introduces cost and potential failure.

**Real-world analogy.** A route planner follows a fixed itinerary until a closure requires a detour. It can choose only routes that are open and affordable.

**Best used for.** Variable-length tasks such as evidence gathering, troubleshooting with read-only tools and routing requests across specialists.

### 2. How It Works (Intuition & Algorithm)

~~~text
Define states, permitted actions, stopping rules and budgets
      |
      v
Choose a legal action, validate its arguments and observe the result
      |
      v
Update the state, verify success or stop with an explicit reason
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Workflow chaining** | Use fixed stages when the correct sequence is known. |
| **2. Routing** | Choose a specialist or path using a declared input contract. |
| **3. Parallel branches** | Run independent checks together and define how conflicting results are resolved. |
| **4. Tool interfaces** | Expose limited operations with typed arguments, documented effects and structured results. |
| **5. State** | Track completed steps, current evidence, permissions and remaining budget explicitly. |
| **6. Planning** | Split a goal into checkable subgoals and revise the plan when observations invalidate assumptions. |
| **7. Observation loop** | Choose an action based on current state and treat tool output as data. |
| **8. Memory** | Separate temporary task state from durable records with explicit scope and retention. |
| **9. Verification** | Check observable outcomes against the original request using independent rules where possible. |
| **10. Human review** | Escalate ambiguous or consequential actions for the required authorization. |
| **11. Permissions** | Limit each tool to the capabilities needed by the current user and task. |
| **12. Stopping and recovery** | Set step, cost and time caps and detect repeated states or failed operations. |
| **13. Trace evaluation** | Measure successful completion, policy compliance, cost and failure location on representative tasks. |

### 3. Visual / Diagram

![AI Agents and Workflows · A retry loop needs a stopping condition even if every single step is valid.](../diagrams/06_agents_workflows.svg)

A retry loop needs a stopping condition even if every single step is valid.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Q$ | m by m transition probabilities between transient states |
| $R$ | m by b transition probabilities into terminal outcomes |
| $I_m$ | identity on transient states |
| $N$ | m by m expected visit counts before stopping |
| $c$ | m-vector of mean cost per visit |
| $h$ | maximum allowed steps |

$$
P=\begin{bmatrix}Q&R\\0&I_b\end{bmatrix},\qquad N_h=I_m+Q+\cdots+Q^{h-1},\quad B_h=N_h R\tag{1}
$$

Assume a fixed policy with a state that captures the relevant history. P is the full transition matrix and terminal states remain terminal. Starting from a transient state, reaching a terminal outcome at step t requires t minus one transient transitions followed by a terminal transition. Sum those disjoint probabilities.

$$
B_{h+1}=R+QB_h,\quad B_0=0,\qquad C_h=N_h c,\quad u_h=Q^h\mathbf1_m\tag{2}
$$

Each row of $B_h$ gives terminal probabilities. $C_h$ is expected spend and $u_h$ is remaining unfinished mass. For a hard cap handle that mass as a separate timeout. Compare policies using verified success and cost. A transition model is useful for planning but cannot enforce authorization.

#### Worked example

Multiply **Transient transitions** by **One-step success**. Predict the shape of **Success at step two** and work out its first entry.

![Transient transitions times One-step success gives Success at step two](../diagrams/matrix/06_agents_workflows.svg)

$$
\begin{bmatrix}0&0.8\\0.25&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\0.75\end{bmatrix}=\begin{bmatrix}0.6\\0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (0.8)(0.75)=0.6$. Search moves to verification with probability 0.8. Verification succeeds with probability 0.75 and otherwise returns to search. Starting at search gives 0.6 probability of success exactly on step two. The remaining search probability 0.2 ends in failure.

#### When can we remove the cap in the mathematical model?

If the largest absolute eigenvalue of Q is below one, repeated transient powers approach zero. Multiply the finite series by identity minus Q and cancel neighboring terms.

$$
(I_m-Q)N_h=I_m-Q^h,\qquad N=(I_m-Q)^{-1},\quad B=NR\tag{4}
$$

The infinite series then has finite expected visit counts. In practice retain caps because estimated transitions and real costs can change.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Step limit | maximum loop length | stops before verification | spends on repeated failures |
| Evidence threshold | confidence required to finish | unsupported answers | excessive deferrals |

**Strengths**

- Can recover from incomplete observations.
- Traces expose where a workflow fails.

**Limitations**

- Mistakes can propagate across steps.
- Changing policies can invalidate past transition estimates.

**Time and space.** Dense dynamic programming for b outcomes over h steps costs $O(hm^2b)$ time and $O(m^2+mb)$ working memory. A live run uses at most h steps, each with its own inference and tool costs.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate a search and verification loop, compare observed completion rates with matrix predictions, and inspect what happens at the cap.

**Sanity check.** Success, failure and unfinished probability must sum to one at every horizon. A single search cannot complete verification.

[Open the problem set](../notebooks/06_agents_workflows.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a model authorize its own proposed action?**

<details>
<summary>Worked solution</summary>

No. The application must independently check identity, permissions, input constraints and required approvals before running a tool.

</details>

**Related topics.** [LLM API Engineering](../notes/02_llm_api_engineering.md) · [Retrieval-Augmented Generation](../notes/05_rag.md) · [Generative AI Application Architecture](../notes/09_application_architecture.md)

Further reading · [ReAct](https://arxiv.org/abs/2210.03629) · [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) · [OWASP · Prompt injection](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)

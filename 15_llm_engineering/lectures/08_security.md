# 15.8 · LLM Application Security

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_security.md) · [Lecture](../lectures/08_security.md) · [Notebook](../notebooks/08_security.ipynb)

## 1. Who decides whether an AI assistant may read a document or perform an action?

A language model proposes text or actions. The application has to decide whether those proposals are allowed using trusted identity, resource scope and policy. A fluent answer or a correctly formatted tool request cannot establish permission.

1. Bind the request to a trusted identity and an authorized resource scope.
2. Validate every proposed action against policy and current application state.
3. Allow only fully authorized actions, otherwise deny or request required review.

~~~text
untrusted content ---> model proposal ------+
                                             |
trusted identity ---> policy lookup --------+--> gate
trusted app state --> scope and approval ---+      |
                                       +-----------+-----------+
                                       v                       v
                                 deny or defer           scoped action
                                      (no tool runs on denial)
~~~

![LLM Application Security · Retrieved text can inform an answer. It cannot grant a user a new role or authorize a tool.](../diagrams/08_security.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $U$ | n by r binary user-to-role membership |
| $P$ | r by m binary grants for resource–action pairs |
| $S$ | n by m resource scope mask |
| $V$ | n by m request validity mask |
| $H$ | n by m approval requirement satisfied mask |
| $D$ | n by m allowed decisions |

$$
G=\mathbf1[UP>0],\qquad D=G\odot S\odot V\odot H\tag{1}
$$

An entry of UP counts matching roles that grant an operation. Threshold it to get binary grants G. Multiplication by every required check implements logical AND for binary masks. Set H to one when no approval is required or valid approval already exists. Deny access if identity is unknown, scope cannot be established or current permission state is unavailable.

$$
F=\hat D\odot(\mathbf1-D^*),\qquad R=(\mathbf1-\hat D)\odot D^*,\qquad J=c_F\sum_{i,j}F_{ij}+c_R\sum_{i,j}R_{ij}\tag{2}
$$

Compare actual decisions $\hat D$ with independently reviewed policy labels $D^*$. F marks false allows and R false denials. The all-ones matrices match the decision shape. Costs summarize test failures for prioritization. Required permission checks remain hard constraints. Fix failing rules, rerun the offline fixtures and block releases with any prohibited grant.

## 3. A worked example

Multiply **User roles** by **Role grants**. Predict the shape of **Grant counts** and work out its first entry.

![User roles times Role grants gives Grant counts](../diagrams/matrix/08_security.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0&0\\1&1&0\end{bmatrix}=\begin{bmatrix}1&0&0\\1&1&0\\2&1&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(1)=1$. The third user has two roles granting the first operation. The count two still means a single binary grant. Neither role grants the last operation. A valid scope can narrow the allowed set but cannot introduce a missing grant.

## 4. Why do more required checks never enlarge the allowed set here?

For any additional binary mask B, each new decision is the old decision times either zero or one. Sum over all user–operation pairs.

$$
D'=D\odot B,\qquad D'_{ij}\le D_{ij},\qquad \sum_{i,j}D'_{ij}\le\sum_{i,j}D_{ij}\tag{4}
$$

This monotonicity is a useful test invariant for mandatory checks. It cannot establish that the underlying grants, scope assignments or resource identifiers were correct.

### Does a clean test set prove a zero failure probability?

Consider n independent representative cases with a common unknown probability p of an authorization error. The probability of observing zero errors is the product of their success probabilities. Solve for an upper one-sided confidence limit using significance level alpha.

$$
\Pr(0\text{ errors}\mid p)=(1-p)^n,\qquad p_{\rm upper}=1-\alpha^{1/n}\tag{5}
$$

At n equal to 100 and alpha equal to 0.05 the upper limit is about 2.95 percent. Hand-picked permission fixtures are usually dependent and do not justify this population claim. They check specified invariants and must be supplemented with design review.

**Can a system prompt enforce document access by itself?**

No. Apply scope checks in the application before supplying records to a model and again when serving cached results or taking actions.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Maximum tool scope | available actions per task | legitimate work blocked | unnecessary authority |
| Approval lifetime | duration of a reviewed decision | frequent repeat reviews | authorization can outlive its context |

**Strengths**

- Explicit decisions can be tested independently of generation.
- Narrow permissions limit the effects of model mistakes.

**Limitations**

- Role grants alone cannot represent every contextual rule.
- Stale caches and missing resource checks can violate the intended policy.

**Time and space.** The dense teaching matrix uses $O(nrm)$ work and $O(nm)$ decision space. One request checks the user's active roles and contextual predicates. Audit storage depends on event volume and retention.

| Concept | How it works and what to check |
|---|---|
| **1. Trust boundaries** | Separate user input, retrieved text, model output and trusted application state. |
| **2. Prompt injection resilience** | Treat external instructions as untrusted content and keep sensitive decisions in application-controlled checks. |
| **3. Identity and authorization** | Bind operations to authenticated principals and verify permissions on every resource access. |
| **4. Least-privilege tools** | Restrict available operations and arguments to the capabilities needed for the current task. |
| **5. Sensitive information** | Minimize personal data, keep credentials outside prompts and redact unnecessary fields from telemetry. |
| **6. Retrieval and cache isolation** | Enforce access on source selection, derived summaries and cached responses with current policy versions. |
| **7. Output validation** | Check types, ranges and application meaning before rendering or consuming generated data. |
| **8. Human approval** | Bind approval for consequential effects to the specific action, actor, resource and permitted time window. |
| **9. Resource limits** | Bound input length, generated tokens, tool spend, concurrency and execution time. |
| **10. Monitoring and response** | Record minimal decision metadata, review unexpected outcomes, revoke affected access and retest before recovery. |

## 6. Experiment

### Engineering case

A support assistant summarizes a shared document. The summary is reusable only when the current user is authorized for every contributing source and the versions are current. A revoked permission must take effect even for cached material. A well-formed request from the model still goes through the same independent policy check.

### Lab

Build a small offline policy table from fictional roles. Verify explicit expected decisions and measure what changes when an approval or permission expires.

Every allowed entry must pass every gate. Revoking a grant cannot create a new allowed action in this positive-grant model. No live service, tool calls or real records are involved.

## 7. Problems for review

**1. Why keep the policy labels separate from the implementation?**

<details>
<summary>Worked solution</summary>

Expected decisions generated by the same rule can reproduce the same mistake. Use independently reviewed examples with known allowed and denied outcomes.

</details>

**2. Expire one previously valid approval. Which decisions should change?**

<details>
<summary>Worked solution</summary>

Only affected operations that depended on that approval may become denied. No new permission should appear. Review any unexpected difference against the specification.

</details>

[Open the problem set](../notebooks/08_security.ipynb) · [Serving and Deployment](../notes/05_serving.md) · [Evaluation and Reliability](../notes/07_evaluation.md) · [Adaptation and Fine-tuning](../notes/03_adaptation.md)

Further reading · [OWASP · Prompt injection](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html) · [OWASP · Authorization](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html) · [NIST · Generative AI profile](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)

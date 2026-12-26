# 17.6 · Model Registry and Governance

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_registry_governance.md) · [Lecture](../lectures/06_registry_governance.md) · [Notebook](../notebooks/06_registry_governance.ipynb)

## 1. Which model version is authorized to serve a particular use case?

A registry links a model artifact to its training run, data, evaluation evidence and lifecycle status. Governance specifies who can approve its intended use, which requirements apply and how an earlier decision can be reviewed or reversed.

1. Register an immutable version with its full provenance and input contract.
2. Check mandatory evidence, scope and approval status against the applicable policy.
3. Move the deployment reference only to a qualified, tested version and retain the previous reference.

~~~text
run -> immutable version -> evidence review -- pass --> serving alias
                                   |                          |
                                hold                     prior version
~~~

![A high-quality candidate may still need a latency test or an approval. Keep version identity separate from the movable serving reference.](../diagrams/06_registry_governance.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $E$ | m versions by k checks binary evidence matrix |
| $r$ | binary vector selecting mandatory checks |
| $u$ | m-vector counting unmet required checks |
| $q$ | quality scores for comparable versions |
| $\mathcal F$ | versions passing every applicable mandatory check |

Set an entry to one only for a current, verified pass. A failed or missing required check both block a release. Retain their distinct reasons in the audit record. For a common policy count missing requirements.

$$
u=(\mathbf1_{m\times k}-E)r,\qquad \mathcal F=\{i:u_i=0\}\tag{1}
$$

Each term in a row sum is nonnegative, so zero certifies that every selected check passed. Among candidates meeting the same use-case requirements, apply the declared selection criterion.

$$
i^*\in\arg\max_{i\in\mathcal F}q_i\tag{2}
$$

If the set is empty, defer promotion. A missing requirement must never be compensated by extra accuracy. This matrix summarizes policy evidence. It does not issue approvals or confer access by itself.

## 3. A worked example

Multiply **Evidence gaps** by **Required checks**. What shape should **Missing counts** have? Calculate its first entry before continuing.

![Evidence gaps times Required checks gives Missing counts](../diagrams/matrix/06_registry_governance.svg)

$$
\begin{bmatrix}0&0&1\\0&0&0\\1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}1\\0\\1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (0)(1) + (1)(1)=1$. For checks quality, latency and approval, the first version lacks approval, the second passes and the third lacks quality evidence. Only version two qualifies.

#### How much can a new requirement change?

Suppose a new mandatory check has pass indicator $z_i$ for version i. Existing evidence stays unchanged.

$$
u_i'=u_i+1-z_i,\qquad\mathcal F'\subseteq\mathcal F\tag{4}
$$

Adding a required check can remove candidates or leave eligibility unchanged. It cannot make an ineligible version eligible.

## 4. Extending the model

### How can we trace a defective dataset?

Let A be a binary dataset-to-run incidence matrix and B a run-to-version incidence matrix. Their product counts two-hop dependency paths.

$$
D_{ij}=\mathbf1[(AB)_{ij}>0]\tag{5}
$$

A positive entry marks a recorded route from dataset i to version j. Review every reachable deployment. Real lineage can include multiple intermediate stages, and missing edges can hide affected versions.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Quality floor | minimum measured quality | weak candidates pass | no eligible version |
| Evidence lifetime | maximum age of verification | unnecessary repeat reviews | stale results accepted |

**Strengths**

- Supports reconstruction of past decisions.
- Makes rollback targets explicit.

**Limitations**

- Recorded evidence can be incomplete or stale.
- A common gate can miss subgroup-specific issues.

**Time and space.** Checking m versions against k controls costs $O(mk)$ work and evidence storage. Selecting the highest eligible score is linear in m. An ordinary request loads or references the resolved version separately.

| Concept | How it works and what to check |
|---|---|
| **1. Artifact identity** | Give each stored model and dependency bundle a stable version. |
| **2. Lineage** | Connect dataset, code, configuration, run and output identifiers. |
| **3. Input signature** | Record expected names, types, shapes and missing-value conventions. |
| **4. Model card** | Document intended use, data limitations and subgroup performance. |
| **5. Evidence bundle** | Link evaluation results, robustness checks and operational tests. |
| **6. Policy version** | Retain the rules used for each historical decision. |
| **7. Ownership** | Assign technical, operational and review responsibilities. |
| **8. Access control** | Separate publishing, approval and production deployment capabilities. |
| **9. Approval workflow** | Record the reviewer, scope, time and required supporting evidence. |
| **10. Aliases and rollback** | Use a movable deployment reference pointing to a specific immutable version. |
| **11. Retention and retirement** | Preserve required evidence while removing expired deployments and obsolete references. |

## 6. Engineering case and experiment

Three versions pass different requirements. The team has evidence for a new latency test and its expiry date. Keep the old policy snapshot independent of later changes so the earlier decision can be reconstructed without rewriting history.

**Lab.** Evaluate a fictional registry under two policy versions, apply an evidence expiry and identify which releases remain eligible.

**Check.** No failed mandatory item may be overridden by a higher quality score. An empty set must return an explicit hold.

## 7. Problems for review

**1. If quality is 99 percent but approval is missing, can it pass?**

<details>
<summary>Worked solution</summary>

No when approval is mandatory.

</details>

**2. How should missing and failed tests differ?**

<details>
<summary>Worked solution</summary>

Both block a mandatory gate but need different investigation records.

</details>

**3. Why retest a rollback target?**

<details>
<summary>Worked solution</summary>

Current dependencies or schemas may have changed since the earlier deployment.

</details>

[Open the problem set](../notebooks/06_registry_governance.ipynb) · [Experiment Management](../notes/02_experiment_management.md) · [Model Deployment and Serving](../notes/07_deployment_serving.md) · [CI/CD/CT for ML](../notes/08_ci_cd_ct.md)

Further reading · [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/) · [Model cards](https://arxiv.org/abs/1810.03993) · [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)

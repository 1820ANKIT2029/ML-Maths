# 07.4d · Hallucination Detection and Mitigation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/34_hallucination.md) · [Lecture](../lectures/34_hallucination.md) · [Notebook](../notebooks/34_hallucination.ipynb)

**Syllabus coverage.** Hallucination Detection & Mitigation

## 1. How can we tell which part of an answer lacks evidence?

Break an answer into checkable claims and compare each claim with source passages. A fluent sentence may contain a supported date and an unsupported quantity.

![atomic claims → retrieve evidence → judge support → cite or abstain](../diagrams/34_hallucination.svg)

Split the answer into claims and gather supporting and conflicting passages for each. Estimate support and send weak claims back for revision, additional evidence or abstention.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $S$ | m claims by k passage support scores |
| $u$ | best score per claim |
| $w$ | nonnegative importance weights |
| $\tau$ | acceptance threshold |
| $a$ | binary vector of accepted claims |
| $y$ | verified binary support labels |
| $C,R$ | weighted coverage and unweighted error among accepted claims |

$$
u_i=\max_j S_{ij},\qquad a_i=\mathbf1[u_i\ge\tau],\qquad C=\frac{w^\top a}{w^\top\mathbf1}\tag{1}
$$

The weighted coverage $C$ measures accepted mass, assuming positive total weight. To measure errors obtain independent human labels $y_i$ indicating factual support. Restrict the denominator to accepted claims.

$$
R=\frac{a^\top(\mathbf1-y)}{\mathbf1^\top a}\tag{2}
$$

This unweighted risk is undefined exactly when $\mathbf1^\top a=0$. With weights $(0,1)$ and acceptance $(1,0)$, coverage is zero but one accepted claim still determines the risk. For strictly positive weights, zero coverage and zero accepted claims coincide. A maximum over noisy passages can overstate support. Inspect contradictions, require evidence for each claim, retrieve missing sources or abstain. Repeated samples agreeing is a consistency signal, not proof.

## 3. A worked example

Use **Evidence scores** as the left matrix and **Passage prior** as the right. Predict the shape of **Average support** and compute the top-left entry.

![Evidence scores times Passage prior gives Average support](../diagrams/matrix/34_hallucination.svg)

$$
\begin{bmatrix}9/10&1/5\\2/5&3/10\\1/10&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5\\2/5\end{bmatrix}=\begin{bmatrix}31/50\\9/25\\19/50\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(3/5) + (1/5)(2/5)=31/50$. A weighted mean gives 0.62 for claim one while the strongest passage scores 0.9. These rules answer different questions about evidence.

## 4. Can a stricter threshold increase observed error?

Yes. If a false claim scores 0.95 and a true one 0.8, raising the threshold from 0.7 to 0.9 raises accepted error from one half to one.

### Why can retrieving more weak evidence create false confidence?

If each unrelated passage independently crosses a threshold with probability 0.05, ten such passages produce at least one spurious hit with probability $1-0.95^{10}\approx0.401$. Calibrate the maximum at the actual retrieval depth.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Threshold | required support | unsupported answers pass | many abstentions |

**Strength.** Claim-level checks localize errors.

**Assumptions and limitations.** Calibrate on labeled claims and keep source documents separated across splits.

**Time and space.** A full score grid uses $O(mk)$ comparisons and storage.

## 6. Experiment

Plot coverage and accepted error for a deliberately overconfident false claim.

<details>
<summary>Interpret the diagnostic</summary>

The final accepted set contains one false claim. The curve demonstrates why threshold selection needs labels.

</details>

## 7. Problem set

1. Can a stricter threshold increase observed error?
2. Use **Evidence scores** as the left matrix and **Passage prior** as the right. Predict the shape of **Average support** and compute the top-left entry.
3. Plot coverage and accepted error for a deliberately overconfident false claim.

[Open the problem set](../notebooks/34_hallucination.ipynb) · [Retrieval-Augmented Generation](../notes/31_rag.md) · [LLM-as-a-Judge](../notes/44_llm_judge.md)

Further reading · [SelfCheckGPT](https://arxiv.org/abs/2303.08896)

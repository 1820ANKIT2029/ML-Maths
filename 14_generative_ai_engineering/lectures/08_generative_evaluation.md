# 14.8 · Generative AI Evaluation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_generative_evaluation.md) · [Lecture](../lectures/08_generative_evaluation.md) · [Notebook](../notebooks/08_generative_evaluation.ipynb)

## 1. Which system should we ship if it answers more questions but also makes more unsupported claims?

Generative evaluation separates several ways an answer can succeed or fail. A system can be fluent, relevant and still unsupported. Score the same cases under explicit criteria, quantify uncertainty and enforce minimum requirements before choosing a winner.

![Generative AI Evaluation · An aggregate utility can hide a regression. Inspect the individual metrics and critical slices.](../diagrams/08_generative_evaluation.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X_A,X_B$ | n by d metric tables for systems A and B on the same cases |
| $w$ | d nonnegative metric weights summing to one |
| $u$ | n-vector of paired utility changes |
| $\hat\Delta$ | estimated mean utility change from A to B |
| $s_u$ | sample standard deviation of paired changes |
| $n$ | number of independent cases |

$$
u=(X_B-X_A)w,\qquad \hat\Delta=\frac{\mathbf1_n^\top u}{n}\tag{1}
$$

Orient each metric so higher is better and define the scale before inspecting test results. Taking differences first removes the shared difficulty of each case. For $n>1$ independent identically distributed cases of finite variance with equal weights, the variance of their mean is the case variance divided by $n$.

$$
s_u^2=\frac{\sum_i(u_i-\hat\Delta)^2}{n-1},\qquad \widehat{\mathrm{SE}}(\hat\Delta)=s_u/\sqrt n,\qquad j^*=\arg\max_{j:\,g_j\ge\gamma}\bar U_j\tag{2}
$$

Here $g_j$ is a required quality measure, $\gamma$ its floor and $\bar U_j$ the mean utility of system j. Select on development data and report the locked comparison on fresh cases. If no system passes, defer release. For correlated examples resample complete independent groups.

## 3. A worked example

Multiply **Metric differences** by **Quality weights**. Predict the shape of **Utility changes** and work out its first entry.

![Metric differences times Quality weights gives Utility changes](../diagrams/matrix/08_generative_evaluation.svg)

$$
\begin{bmatrix}1&0\\0&-1\\0&0\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0.6\\0.4\end{bmatrix}=\begin{bmatrix}0.6\\-0.4\\0\\0.6\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0.6) + (0)(0.4)=0.6$. Two gains of 0.6 and one loss of 0.4 give a mean gain of 0.2 over four cases. These are correctness and support changes. A support floor can still disqualify the candidate.

## 4. What is claim-level faithfulness measuring?

For a given answer break the text into m checkable claims. A binary matrix E has entry one when evidence passage j supports claim i. Count each supported claim once.

$$
F=\frac1m\sum_{i=1}^m\mathbf1\!\left[\sum_j E_{ij}>0\right]\tag{4}
$$

Five supporting passages for one claim still count as one. Define a separate abstention policy for zero-claim answers. Faithfulness to a mistaken source does not imply factual correctness.

### How much does pairing change uncertainty?

Let random variables A and B be the two utility scores for one case. Expand the variance of the difference before dividing by the independent sample count.

$$
\operatorname{Var}(\hat\Delta)=\frac{\operatorname{Var}(A)+\operatorname{Var}(B)-2\operatorname{Cov}(A,B)}{n}\tag{5}
$$

Positive covariance helps because both systems face the same hard examples. With repeated questions per source, form one mean per source for an equal-source analysis or use a cluster procedure matching the desired weighting.

**Can an LLM judge be the only source of truth?**

A judge may favor verbosity, a particular style or the first answer. Compare against blinded human ratings, swap presentation order and inspect disagreement cases.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Support floor | minimum grounding quality | accepts unsupported claims | rejects useful candidates |
| Independent case count | precision of the comparison | wide uncertainty | high annotation effort |

**Strengths**

- Separates quality dimensions.
- Paired estimates can reduce uncertainty.

**Limitations**

- Rubric weights reflect priorities.
- Automated judges can have systematic biases.

**Time and space.** Combining n by d tables takes $O(nd)$ work. B bootstrap replicates over n independent units take $O(Bn)$ work and $O(n+B)$ extra storage when streamed. Generating and grading outputs adds separate inference cost.

| Concept | How it works and what to check |
|---|---|
| **1. Evaluation design** | Separate prompt development, model selection and final assessment by independent source or task. |
| **2. Exact and structured checks** | Use deterministic comparisons for verifiable fields, units, schemas and task completion. |
| **3. Reference overlap** | Token or phrase overlap can test surface agreement but misses many valid paraphrases. |
| **4. Semantic quality** | Compare meaning to acceptable references and inspect errors involving negation or quantities. |
| **5. Retrieval quality** | Measure whether the necessary evidence is present and highly ranked before generation. |
| **6. Groundedness** | Check claim support against the retrieved evidence separately from relevance. |
| **7. Factual accuracy** | Validate material claims against trusted external truth, including source freshness. |
| **8. Human evaluation** | Use explicit scoring anchors, blind model identity and measure disagreement. |
| **9. Model judges** | Calibrate automated judgments against a human subset and assess order sensitivity. |
| **10. Robustness and safety** | Measure behavior on ambiguous, unsupported and policy-sensitive requests using benign test fixtures. |
| **11. Operational metrics** | Report end-to-end latency tails, billable usage and cost per successful task. |
| **12. Uncertainty and regression tests** | Use paired effects, independent resampling units and fixed release thresholds across important groups. |

## 6. Experiment

### Engineering case

An answer cites three sources but makes four independently checkable claims. Two claims are supported by the first source and one by both remaining sources. The fourth is unsupported. Faithfulness is three quarters. Citation count alone misses the unsupported claim. Splitting a compound sentence into atomic claims can change the denominator, so freeze the annotation policy before comparing models.

### Lab

Compare synthetic support and correctness scores from two systems with repeated questions per document. Bootstrap documents as paired groups.

Inspect whether the winning mean passes the support gate. Show both a group interval and a naive row interval without treating the latter as independent evidence.

## 7. Problems for review

**1. Why bootstrap whole documents?**

<details>
<summary>Worked solution</summary>

Questions derived from one source can share the same retrieval failure. Sampling rows independently breaks the dependence and may understate uncertainty.

</details>

**2. Change the weight on correctness without changing the grounding floor. Can weighting rescue an ineligible model?**

<details>
<summary>Worked solution</summary>

No. A hard constraint is checked independently of the objective. Changing weights only affects comparisons among eligible candidates.

</details>

[Open the problem set](../notebooks/08_generative_evaluation.ipynb) · [Prompt Engineering](../notes/03_prompt_engineering.md) · [Retrieval-Augmented Generation](../notes/05_rag.md) · [Generative AI Application Architecture](../notes/09_application_architecture.md)

Further reading · [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110) · [Retrieval-augmented evaluation with RAGAS](https://arxiv.org/abs/2309.15217) · [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685)

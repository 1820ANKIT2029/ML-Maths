# 14.3 · Prompt Engineering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_prompt_engineering.md) · [Lecture](../lectures/03_prompt_engineering.md) · [Notebook](../notebooks/03_prompt_engineering.ipynb)

## 1. When does a better instruction improve the answer, and how can we tell?

A prompt supplies the task, examples and constraints that condition a fixed model. A polished example can be misleading. Evaluate several prompt versions on the same development cases before locking one for independent testing.

![Prompt Engineering · A case used to rewrite the prompt belongs to development even if no model weights changed.](../diagrams/03_prompt_engineering.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $s_j$ | candidate prompt j including demonstrations |
| $x_i,y_i$ | input and reference for case i |
| $f_\theta$ | model with fixed parameters |
| $L$ | n cases by m prompts matrix of average task losses |
| $w$ | n nonnegative case weights summing to one |
| $c$ | m-vector of mean token costs |
| $\lambda$ | loss units per cost unit |

$$
L_{ij}=\frac1R\sum_{r=1}^{R}\ell(f_\theta(s_j,x_i;\xi_r),y_i),\qquad J=L^\top w+\lambda c\tag{1}
$$

Here R is the number of samples per case and $\xi_r$ captures generation randomness. For classification take loss one for an incorrect or invalid label and zero otherwise. Weighted column means emphasize important cases. Costs need a common conversion into loss units.

$$
j^*=\arg\min_{j:\,c_j\le B} J_j,\qquad \Delta_{ab}=w^\top(L_{\cdot a}-L_{\cdot b})\tag{2}
$$

B is the allowed average cost. If no candidate fits, revise the design. A negative paired difference favors a on loss alone. Choosing a prompt is a discrete optimization over texts. The language model parameters stay fixed throughout.

## 3. A worked example

Multiply **Losses by prompt** by **Case weights**. Predict the shape of **Weighted errors** and work out its first entry.

![Losses by prompt times Case weights gives Weighted errors](../diagrams/matrix/03_prompt_engineering.svg)

$$
\begin{bmatrix}0&1&0&1\\0&0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0.1\\0.4\\0.2\\0.3\end{bmatrix}=\begin{bmatrix}0.7\\0.2\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0.1) + (1)(0.4) + (0)(0.2) + (1)(0.3)=0.7$. The rows here are prompts, so the first factor is the transpose of the loss table. Prompt two has loss 0.2 compared with 0.7. Its advantage vanishes at an additional cost of 0.5 loss units.

## 4. How can one difficult case change the winner?

Let two prompts have conditional error differences of minus 0.2 on ordinary cases and plus 0.6 on difficult cases. Denote the difficult-case fraction by r.

$$
\Delta(r)=-0.2(1-r)+0.6r=-0.2+0.8r\tag{4}
$$

The preference flips at one quarter. This is why a balanced development set and observed deployment frequencies can justify different decisions.

### What uncertainty should repeated generations measure?

Let $D_i$ be the mean paired loss difference across repetitions for independent case i. Compute uncertainty over cases, preserving each case's repeated samples together.

$$
\bar D=\frac1n\sum_iD_i,\qquad \widehat{\mathrm{SE}}(\bar D)=\sqrt{\frac{\sum_i(D_i-\bar D)^2}{n(n-1)}}\tag{5}
$$

This formula uses equal case weights and at least two independent cases. Generating a hundred answers to a single question cannot establish coverage of a hundred different questions.

**Does a valid structured response guarantee correct extraction?**

No. Validate both the output schema and the semantic agreement with the input. Score invalid and unsupported outputs explicitly.

### What is the sampling unit?

For $n>1$ iid cases with independent randomization across cases and finite variance $\sigma_D^2$, $\operatorname{Var}(\bar D)=n\sigma_D^2/n^2$. Substituting the sample variance with denominator $n-1$ yields the displayed standard error. Use shared random draws within a pair if helpful. Reusing the same random effect across different cases can introduce covariance. With fixed nonnegative case weights summing to one and independent errors of common variance, the weighted contrast instead has variance $\sigma_D^2\sum_i w_i^2$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Demonstration count | examples in context | misses rare rules | crowds out current input |
| Cost penalty | price of extra context | expensive prompts dominate | short but inaccurate prompts win |

**Strengths**

- Fast to revise without changing weights.
- Paired results reveal which inputs improve.

**Limitations**

- Sensitive to example order and wording.
- Repeated selection can overfit a benchmark.

**Time and space.** Comparing m candidates on n cases with R repeats needs $nmR$ generations and $O(nm)$ storage for mean losses. Serving uses one selected prompt per call.

| Concept | How it works and what to check |
|---|---|
| **1. Task specification** | State the operation, audience, constraints and what to do when information is missing. |
| **2. Context boundaries** | Separate instructions from supplied evidence. Labels and separators help parsing but cannot enforce authorization. |
| **3. Zero-shot prompting** | Describe the task and allowed labels without demonstrations to establish a baseline. |
| **4. Few-shot prompting** | Show representative input–output examples, including edge cases chosen outside evaluation. |
| **5. Decomposition** | Break a complex task into explicit intermediate outputs that can be checked independently. |
| **6. Output contracts** | Specify required fields, units, allowed values and how to indicate uncertainty. |
| **7. Grounding and abstention** | Request support for factual claims and allow an insufficient-evidence response. |
| **8. Versioning and tests** | Track exact prompt text, examples, model settings, cost and subgroup outcomes across revisions. |

## 6. Experiment

### Engineering case

Consider the instruction “Classify this ticket.” The intended labels and the treatment of ambiguous cases are hidden. A more testable version is “Choose access for sign-in problems, billing for charges, and review when both apply. Return exactly one label.” A ticket reading “I cannot log in to pay an invoice” now tests a specified boundary. Include such a case in held-out assessment without copying it into the demonstrations.

### Lab

Use a deterministic example-matching classifier as a local proxy for in-context classification. Compare two demonstration sets and inspect the rendered prompts.

Verify that demonstration, development and final inputs are disjoint. A proxy illustrates selection mechanics and cannot measure an actual LLM's prompt sensitivity.

## 7. Problems for review

**1. Why freeze the examples as well as the instruction?**

<details>
<summary>Worked solution</summary>

Demonstrations change the conditional distribution. Adding a test case as a demonstration leaks its answer into the evaluation.

</details>

**2. Raise the cost multiplier and repeat selection on development data. When should a shorter prompt win?**

<details>
<summary>Worked solution</summary>

At the point where its saving in converted cost exceeds its disadvantage in task loss. Use a new test set after further redesign.

</details>

[Open the problem set](../notebooks/03_prompt_engineering.ipynb) · [Generative AI Foundations](../notes/01_foundations.md) · [Retrieval-Augmented Generation](../notes/05_rag.md) · [Generative AI Evaluation](../notes/08_generative_evaluation.md)

Further reading · [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) · [Structured outputs and schemas](https://json-schema.org/understanding-json-schema/)

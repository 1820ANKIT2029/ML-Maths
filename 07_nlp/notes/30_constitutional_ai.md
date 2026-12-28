# 07.3l · Constitutional AI

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/30_constitutional_ai.md) · [Lecture](../lectures/30_constitutional_ai.md) · [Notebook](../notebooks/30_constitutional_ai.ipynb)

### 1. The Big Picture (What & Why)

**How can written principles guide an answer revision and a preference comparison?**

Constitutional AI uses principles to guide critiques and revisions. Revised examples can supervise a model. AI judgments on response pairs can also supply preference data for a reward model.

### 2. How It Works (Intuition & Algorithm)

~~~text
draft reply
   |
   +--> principled critique
   |
   +--> revision or ranking
   |
   +--> train and audit
~~~

Apply a principle to a draft, request a revision and compare candidates against the same rubric. Separate the examples used to collect feedback from those used to audit the model.

### 3. Visual / Diagram

![draft reply → principled critique → revision or ranking → train and audit](../diagrams/30_constitutional_ai.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $H$ | responses by d features |
| $D$ | pairwise difference selector |
| $w$ | d reward coefficients |
| $y$ | pair preference probabilities |
| $p$ | predicted preferences |
| $z$ | pairwise reward differences |
| $n$ | number of preference comparisons |
| $L$ | mean soft-label cross entropy |

$$
z=DHw,\qquad p=\sigma(z)\tag{1}
$$

A row of $D$ subtracts the second candidate from the first. Treat the evaluator's preference as a soft target $y_i$. With $n$ comparisons, differentiating binary cross entropy cancels the sigmoid denominator.

$$
L=-[y^\top\log p+(\mathbf1-y)^\top\log(\mathbf1-p)]/n,\qquad \nabla_wL=H^\top D^\top(p-y)/n\tag{2}
$$

This simple preference estimator illustrates the feedback stage. The principles, critique quality and evaluation protocol determine what the labels mean. Validate against independent human judgments, including cases where principles conflict.

#### Worked example

Use **Pair differences** as the left matrix and **Candidate scores** as the right. Predict the shape of **Pair margins** and compute the top-left entry.

![Pair differences times Candidate scores gives Pair margins](../diagrams/matrix/30_constitutional_ai.svg)

$$
\begin{bmatrix}1&-1&0\\0&1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\\0\end{bmatrix}=\begin{bmatrix}1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (-1)(1) + (0)(0)=1$. Both comparisons favor their first candidate by one. Reversing the candidate order negates the margin.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Feedback weight | influence of machine labels | weak effect | judge errors amplified |

**Strength.** Written criteria make disagreements easier to inspect.

**Assumptions and limitations.** Agreement with a biased evaluator cannot establish human agreement.

**Time and space.** Given scores, $n$ pair differences take $O(n)$ time and space with sparse selectors.

### 6. Practical Checks & Companion Notebook

**Experiment.** Mix clean pair preferences with reversed labels and fit an intercept by gradient descent.

**Sanity check.** At a reversal probability of one half, neither reply should be preferred.

[Open the problem set](../notebooks/30_constitutional_ai.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a larger dataset eliminate systematic label bias?**

<details>
<summary>Worked answer</summary>

For a freely fitted common logit $z$ the mean loss derivative is $\sigma(z)-\bar y$ and the second derivative is $\sigma(z)(1-\sigma(z))>0$. Thus the optimum probability equals the average target for $0<\bar y<1$. At either endpoint a finite logit only approaches the optimum. If every target is biased toward one candidate, more copies preserve that bias.

</details>

**Related topics.** [Reinforcement Learning from Human Feedback](../notes/22_rlhf.md) · [LLM-as-a-Judge](../notes/44_llm_judge.md)

Further reading · [Constitutional AI](https://arxiv.org/abs/2212.08073)

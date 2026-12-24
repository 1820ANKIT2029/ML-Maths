# 07.4n · LLM-as-a-Judge

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/44_llm_judge.md) · [Lecture](../lectures/44_llm_judge.md) · [Notebook](../notebooks/44_llm_judge.ipynb)

### 1. The Big Picture (What & Why)

**Is a higher win rate evidence of better answers or a preferred display position?**

A model judge scores responses using a rubric. Reversing presentation order and retaining answer identities helps detect position bias. Human-rated holdouts provide an independent check.

### 2. How It Works (Intuition & Algorithm)

~~~text
paired responses
   |
   +--> swap display order
   |
   +--> apply rubric
   |
   +--> compare judgments
~~~

Define a rubric before viewing candidates. Randomize order, repeat with swapped slots, map results back to candidate identities and audit a sample against human preferences.

### 3. Visual / Diagram

![paired responses → swap display order → apply rubric → compare judgments](../diagrams/44_llm_judge.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $s$ | one if A is first and minus one otherwise |
| $\delta$ | quality gap |
| $b$ | position effect |
| $p_s$ | win probability |
| $\ell_+,\ell_-$ | log odds for A when presented first and second |

$$
p_s=\sigma(\delta+bs),\quad \ell_s=\log\frac{p_s}{1-p_s}\tag{1}
$$

Here $p_s$ is the probability that answer A wins in order $s$. Assume no ties and a constant additive position effect on log odds. Present the same distribution of pairs in both orders. Adding the two log odds cancels position. Subtracting them cancels quality.

$$
\begin{bmatrix}\delta\\b\end{bmatrix}=\frac12\begin{bmatrix}1&1\\1&-1\end{bmatrix}\begin{bmatrix}\ell_+\\\ell_-\end{bmatrix}\tag{2}
$$

This inversion fits a two-condition illustration. For varying prompt difficulty fit paired comparisons with prompt effects. Estimate uncertainty by resampling prompts together with both orders.

#### Worked example

Use **Contrast** as the left matrix and **Log odds** as the right. Predict the shape of **Gap and bias** and compute the top-left entry.

![Contrast times Log odds gives Gap and bias](../diagrams/matrix/44_llm_judge.svg)

$$
\begin{bmatrix}1/2&1/2\\1/2&-1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}6/5\\2/5\end{bmatrix}=\begin{bmatrix}4/5\\2/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(6/5) + (1/2)(2/5)=4/5$. The estimated quality gap is 0.8 and the display effect is 0.4. Averaging raw probabilities would not recover the log-odds gap.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rubric strictness | evidence required | weak replies pass | good replies rejected |

**Strength.** A repeatable rubric enables large comparisons.

**Assumptions and limitations.** Check verbosity, self-preference and disagreement with humans. Avoid evaluator access to training labels.

**Time and space.** Two orders require $2n$ judgments for $n$ pairs and $O(n)$ stored results.

### 6. Practical Checks & Companion Notebook

**Experiment.** Hold the quality gap fixed, vary position bias and recover the gap from the two observed log odds.

**Sanity check.** The two win probabilities separate while their mean log odds remain constant.

[Open the problem set](../notebooks/44_llm_judge.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why avoid averaging first-position wins without tracking identity?**

<details>
<summary>Worked answer</summary>

A judge always choosing the first slot gives answer A one win in two presentations. Its apparent neutrality masks complete order dependence.

</details>

**Related topics.** [Constitutional AI](../notes/30_constitutional_ai.md) · [Hallucination Detection and Mitigation](../notes/34_hallucination.md)

Further reading · [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685)

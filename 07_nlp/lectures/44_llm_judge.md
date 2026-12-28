# 07.4n · LLM-as-a-Judge

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/44_llm_judge.md) · [Lecture](../lectures/44_llm_judge.md) · [Notebook](../notebooks/44_llm_judge.ipynb)

**Syllabus coverage.** LLM-as-a-Judge

## 1. Is a higher win rate evidence of better answers or a preferred display position?

A model judge scores responses using a rubric. Reversing presentation order and retaining answer identities helps detect position bias. Human-rated holdouts provide an independent check.

![paired responses → swap display order → apply rubric → compare judgments](../diagrams/44_llm_judge.svg)

Define a rubric before viewing candidates. Randomize order, repeat with swapped slots, map results back to candidate identities and audit a sample against human preferences.

## 2. From the model to the equation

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

## 3. A worked example

Use **Contrast** as the left matrix and **Log odds** as the right. Predict the shape of **Gap and bias** and compute the top-left entry.

![Contrast times Log odds gives Gap and bias](../diagrams/matrix/44_llm_judge.svg)

$$
\begin{bmatrix}1/2&1/2\\1/2&-1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}6/5\\2/5\end{bmatrix}=\begin{bmatrix}4/5\\2/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(6/5) + (1/2)(2/5)=4/5$. The estimated quality gap is 0.8 and the display effect is 0.4. Averaging raw probabilities would not recover the log-odds gap.

## 4. Why avoid averaging first-position wins without tracking identity?

A judge always choosing the first slot gives answer A one win in two presentations. Its apparent neutrality masks complete order dependence.

### Why resample by prompt instead of presentation?

Two orders of the same pair share question difficulty and answer quality. If 100 independent prompts each have two perfectly correlated outcomes, the effective sample count remains 100. Treating them as 200 understates the standard error by a factor of $\sqrt2$.

### Why paired presentation changes uncertainty

Suppose $n$ independent prompts have two scores each with variance $v$ and within-pair correlation $\rho$. The variance of their equally weighted mean is
$$
\frac{n(2v+2\rho v)}{(2n)^2}=\frac{v(1+\rho)}{2n}.
$$
The variance-equivalent number of independent scores is $2n/(1+\rho)$ for $\rho>-1$ and $v>0$. The factor $\sqrt2$ in the example is the standard-error inflation at $\rho=1$. The two-logit inversion assumes probabilities strictly between zero and one. Observed all-win cells need an explicit estimation convention.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rubric strictness | evidence required | weak replies pass | good replies rejected |

**Strength.** A repeatable rubric enables large comparisons.

**Assumptions and limitations.** Check verbosity, self-preference and disagreement with humans. Avoid evaluator access to training labels.

**Time and space.** Two orders require $2n$ judgments for $n$ pairs and $O(n)$ stored results.

## 6. Experiment

Hold the quality gap fixed, vary position bias and recover the gap from the two observed log odds.

<details>
<summary>Interpret the diagnostic</summary>

The two win probabilities separate while their mean log odds remain constant.

</details>

## 7. Problem set

1. Why avoid averaging first-position wins without tracking identity?
2. Use **Contrast** as the left matrix and **Log odds** as the right. Predict the shape of **Gap and bias** and compute the top-left entry.
3. Hold the quality gap fixed, vary position bias and recover the gap from the two observed log odds.

[Open the problem set](../notebooks/44_llm_judge.ipynb) · [Constitutional AI](../notes/30_constitutional_ai.md) · [Hallucination Detection and Mitigation](../notes/34_hallucination.md)

Further reading · [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685)

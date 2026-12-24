# 07.3b · Causal Language Modeling

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/20_causal_lm.md) · [Lecture](../lectures/20_causal_lm.md) · [Notebook](../notebooks/20_causal_lm.ipynb)

**Syllabus coverage.** CLM

## 1. How can all next-token predictions be trained in parallel?

A causal model predicts each next word from the available prefix. Training supplies every prefix at once. At generation time the model must first choose the token that extends the prefix.

![shift targets → mask future keys → normalize logits → predict next ID](../diagrams/20_causal_lm.svg)

Pair each prefix with the following token. Hide later keys before softmax, gather target probabilities and average their negative logs over valid predictions.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $x_t$ | token t among T tokens |
| $Q,K$ | T by d queries and keys |
| $M$ | causal score mask |
| $Z$ | T by V logits |
| $p_t$ | next distribution |
| $A$ | T by T causal attention matrix |
| $L$ | mean negative log probability |
| $\mathrm{PPL}$ | perplexity |

$$
p(x_{1:T})=\prod_t p(x_t\mid x_{<t}),\qquad A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt d+M)\tag{1}
$$

Use zero mask entries through the diagonal and negative infinity to its right. Row $t$ sees token $t$ and predicts $t+1$. Taking negative logs converts the product into a sum. Condition on the first token below.

$$
p_t=\operatorname{softmax}(Z_t),\qquad L=-\frac1{T-1}\sum_{t=1}^{T-1}\log p_t(x_{t+1}),\quad \mathrm{PPL}=e^L\tag{2}
$$

Perplexity is the reciprocal geometric mean probability of observed continuations. Compare it only on equivalent tokenizations and evaluation masks.

## 3. A worked example

Use **Causal mix** as the left matrix and **Values** as the right. Predict the shape of **Context** and compute the top-left entry.

![Causal mix times Values gives Context](../diagrams/matrix/20_causal_lm.svg)

$$
\begin{bmatrix}1&0&0\\1/2&1/2&0\\1/5&3/10&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\\8\end{bmatrix}=\begin{bmatrix}2\\3\\28/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(4) + (0)(8)=2$. The second output is three. No change to the final value can change that prefix.

## 4. Can zeroing future weights after softmax leak data?

Yes. The denominator still contains future logits. Remove them before normalizing or renormalize over valid keys.

### How should documents of different lengths be combined?

One scored token with loss zero and three with loss two give mean token loss $(0+6)/4=1.5$. Averaging the two document means gives one. Corpus perplexity uses $e^{1.5}$ for this token-weighted convention.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Context length | visible history | lost references | costly attention |

**Strength.** The chain rule defines a normalized sequence model for fixed length.

**Assumptions and limitations.** Padding and prompt-only rows may need loss masks.

**Time and space.** Dense attention costs $O(T^2d)$ work with $O(T^2)$ explicit scores per head.

## 6. Experiment

Change only the last logit and compare two implementations of masking at the first position.

<details>
<summary>Interpret the diagnostic</summary>

The correct first weight is one for every future logit.

</details>

## 7. Problem set

1. Can zeroing future weights after softmax leak data?
2. Use **Causal mix** as the left matrix and **Values** as the right. Predict the shape of **Context** and compute the top-left entry.
3. Change only the last logit and compare two implementations of masking at the first position.

[Open the problem set](../notebooks/20_causal_lm.ipynb) · [Masked Language Modeling](../notes/19_masked_lm.md) · [Text Generation](../notes/52_text_generation.md)

Further reading · [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

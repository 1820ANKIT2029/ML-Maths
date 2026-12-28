# 07.5a · Neural Machine Translation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/45_translation.md) · [Lecture](../lectures/45_translation.md) · [Notebook](../notebooks/45_translation.ipynb)

**Syllabus coverage.** NMT

## 1. How does a translator choose a word when the two languages use different orders?

Neural machine translation (NMT) encodes a source sentence, then generates a target sentence one token at a time. Cross-attention lets each target position read a different combination of source words.

![source tokens → encoder states → target queries → translated sequence](../diagrams/45_translation.svg)

Encode the complete source, supply the target prefix and compute one source distribution for each prediction. During evaluation let the model condition on its own previous choices and compare with reference translations.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X,Y$ | source and target sequences |
| $Q$ | m target queries of width d |
| $K,V$ | n source keys and values |
| $A$ | m by n alignment weights |
| $C$ | contexts |
| $y_t$ | token at target position t |
| $\theta$ | model parameters |
| $L$ | summed target negative log likelihood |

$$
A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt d),\qquad C=AV\tag{1}
$$

The target prefix supplies each query. All unpadded source keys are available. The probability chain rule conditions on the source and earlier target words. Taking negative logs converts the conditional product to a sum.

$$
L=-\sum_{t=1}^m\log p_\theta(y_t\mid y_{<t},X),\qquad \nabla_V L=A^\top\nabla_C L\tag{2}
$$

The last equality follows by pairing the output gradient with $A\,dV$ at fixed attention. Training supplies gold prefixes. During generation use earlier predictions and stop at the end token.

## 3. A worked example

Use **Alignment** as the left matrix and **Source features** as the right. Predict the shape of **Contexts** and compute the top-left entry.

![Alignment times Source features gives Contexts](../diagrams/matrix/45_translation.svg)

$$
\begin{bmatrix}1/10&9/10\\4/5&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}1/10&9/10\\4/5&1/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/10)(1) + (9/10)(0)=1/10$. Target one emphasizes source two while target two emphasizes source one. The matrix illustrates reordering without requiring equal sequence lengths.

## 4. What happens if a source word supports two targets?

Its value gradient adds contributions from both queries. For unit output errors the first source receives $0.1+0.8=0.9$.

### How do search and model errors differ?

Suppose the reference translation scores log probability −4 and the decoder returns a translation scoring −6. The search missed a higher-scoring sequence. If the model itself scores an incorrect translation above the reference, wider search alone cannot fix that ranking.

### Trace one source value

Write $G=\partial L/\partial C$. For a fixed alignment matrix, $C_{it}=\sum_j A_{ij}V_{jt}$ gives $\partial L/\partial V_{jt}=\sum_i A_{ij}G_{it}$. Stacking these derivatives gives $A^\top G$. If the same source representation produces both keys and values, its total gradient also includes the path through the keys.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Beam width | candidate translations | early mistakes persist | high latency |

**Strength.** Conditional generation handles unequal lengths.

**Assumptions and limitations.** Attention alone is not a verified alignment. Check omitted entities and names in addition to corpus metrics.

**Time and space.** Cross-attention takes $O(mnd)$ work at equal widths and $O(mn)$ explicit score space.

## 6. Experiment

Sharpen a two-word alignment and compare the weight on the correct reversed order.

<details>
<summary>Interpret the diagnostic</summary>

At low temperature both target rows emphasize their opposite source. Large temperatures approach equal weights.

</details>

## 7. Problem set

1. What happens if a source word supports two targets?
2. Use **Alignment** as the left matrix and **Source features** as the right. Predict the shape of **Contexts** and compute the top-left entry.
3. Sharpen a two-word alignment and compare the weight on the correct reversed order.

[Open the problem set](../notebooks/45_translation.ipynb) · [Causal Language Modeling](../notes/20_causal_lm.md) · [Cross-Lingual and Multilingual NLP](../notes/59_multilingual.md)

Further reading · [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

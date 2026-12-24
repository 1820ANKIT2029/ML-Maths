# 07.5g · Text and Multi-Label Classification

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/51_text_classification.md) · [Lecture](../lectures/51_text_classification.md) · [Notebook](../notebooks/51_text_classification.ipynb)

**Syllabus coverage.** Text & Multi-Label Classification

## 1. Can one article be both science and business news?

Single-label classification chooses one category. Multi-label classification permits any subset. A common model shares document features while giving each possible label a binary decision.

![document vectors → label logits → choose normalization → threshold scores](../diagrams/51_text_classification.svg)

Check whether the labels can coexist. Choose a softmax or independent sigmoid head accordingly. Estimate vocabulary and weights from training text and inspect per-label validation precision and recall.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d document rows |
| $W$ | d by K classifier |
| $Y$ | n by K binary targets |
| $Z$ | logits |
| $P$ | label probabilities |
| $L$ | mean per-document sum of binary losses |
| $n,K$ | document and label counts |

$$
Z=XW,\qquad P_{\rm single}=\operatorname{softmax}_{\rm row}(Z),\quad P_{\rm multi}=\sigma(Z)\tag{1}
$$

For multiple labels, sum binary losses per document. A positive label contributes negative log probability and a negative label contributes negative log complement. Differentiation yields

$$
L=\frac1n\sum_{ij}[\log(1+e^{Z_{ij}})-Y_{ij}Z_{ij}],\qquad \nabla_WL=X^\top(P_{\rm multi}-Y)/n\tag{2}
$$

Sigmoid outputs need not sum to one. Shared input features can capture associations but the factorized loss does not explicitly impose logical constraints. Select label thresholds on validation data.

## 3. A worked example

Use **Document vectors** as the left matrix and **Label weights** as the right. Predict the shape of **Logits** and compute the top-left entry.

![Document vectors times Label weights gives Logits](../diagrams/matrix/51_text_classification.svg)

$$
\begin{bmatrix}1&0\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&-1\\0&3\end{bmatrix}=\begin{bmatrix}2&-1\\2&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(0)=2$. The second document has logits $(2,2)$. Both sigmoid probabilities exceed 0.88. Softmax assigns one half to each.

## 4. Why can the best threshold vary by label?

A rare label with many false positives can need a higher cutoff than a frequent, well-separated label. Validate the desired precision–recall trade-off per label.

### When do micro and macro scores disagree?

Suppose two labels have counts $(TP,FP,FN)$ of $(90,0,0)$ and $(0,0,10)$. Macro F1 averages one and zero to 0.5. Micro F1 pools counts to give $180/(180+10)\approx0.947$, hiding failure on the rare label.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Label cutoff | positive predictions | poor precision | low recall |

**Strength.** The model can return zero or multiple labels.

**Assumptions and limitations.** Rare labels can be hidden by micro averages. Report macro F1 as well.

**Time and space.** A dense head costs $O(ndK)$ work and $O(dK+nK)$ parameter and output storage.

## 6. Experiment

Train one classifier per label inside a text pipeline and sweep thresholds on held-out reviews.

<details>
<summary>Interpret the diagnostic</summary>

Check predicted label counts as well as F1. These tiny validation examples are illustrative.

</details>

## 7. Problem set

1. Why can the best threshold vary by label?
2. Use **Document vectors** as the left matrix and **Label weights** as the right. Predict the shape of **Logits** and compute the top-left entry.
3. Train one classifier per label inside a text pipeline and sweep thresholds on held-out reviews.

[Open the problem set](../notebooks/51_text_classification.ipynb) · [Sentiment Analysis](../notes/47_sentiment.md) · [Information Extraction](../notes/49_information_extraction.md)

Further reading · [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)

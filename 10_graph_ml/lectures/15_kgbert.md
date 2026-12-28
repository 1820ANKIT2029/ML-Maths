# 10.3f · KG-BERT · Triple Classification from Text

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/15_kgbert.md) · [Lecture](../lectures/15_kgbert.md) · [Notebook](../notebooks/15_kgbert.ipynb)

**Syllabus coverage.** KGBERT

## 1. Can a model judge a triple from the words describing its entities?

KG-BERT serializes entity descriptions and relation text into one sequence. A transformer can compare the words in context. This helps when names carry meaning, although similar names can also conceal different entities.

![KG-BERT · Triple Classification from Text · The three text spans share an encoder. The classifier reads the contextual CLS state. Replacing a tail changes the entire attention calculation.](../diagrams/15_kgbert.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | length L by width d token embeddings |
| $Q,K,V$ | projected queries keys and values |
| $d_k$ | key dimension |
| $H$ | final contextual states |
| $w,b$ | binary classifier weight and bias |
| $y$ | truth label for a sampled triple |

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad Z=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt{d_k})V\tag{1}
$$

Insert a classification token and separators between text spans. Add position and segment embeddings to word embeddings. In one attention head Z mixes values across all valid positions. The encoder stacks heads, residuals, normalization and feedforward layers. Take the first row of H as a column h.

$$
s=w^\top h+b,\quad p=\sigma(s),\quad L_{\rm cls}=-y\log p-(1-y)\log(1-p),\qquad \nabla_w L_{\rm cls}=(p-y)h\tag{2}
$$

For two logits $u_1,u_0$, dividing by $e^{u_1}$ gives $p=1/(1+e^{u_0-u_1})=\sigma(u_1-u_0)$. Thus set $s=u_1-u_0$. Substitution gives $L_{\rm cls}=\log(1+e^s)-ys$, whose derivative is $p-y$. Multiplying by $\partial s/\partial w=h$ gives the weight gradient, and the encoder receives $(p-y)w$. Fine-tune the head and encoder on observed facts and sampled corruptions. For candidate ranking, re-encode each complete triple. Remove text that directly reveals a held-out answer when evaluating structural inference.

## 3. A worked example

Multiply **CLS attention** by **Span values**. Predict the shape of **Mixed context** and compute its top-left entry.

![CLS attention times Span values gives Mixed context](../diagrams/matrix/15_kgbert.svg)

$$
\begin{bmatrix}1/2&1/3&1/6\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&3\\0&0\end{bmatrix}=\begin{bmatrix}1&1\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (1/3)(0) + (1/6)(0)=1$. A reduced attention head assigns its mass across three span summaries. The mixed vector is (1,1). With weights (2,-1) and zero bias the positive logit is one.

### Why divide dot products by the square root of width?

Assume independent zero-mean unit-variance query and key components. Each coordinate product has variance one. Adding independent products adds their variances.

$$
\operatorname{Var}(q^\top k)=d_k,\qquad \operatorname{Var}(q^\top k/\sqrt{d_k})=1\tag{4}
$$

At width 64 the unscaled score has standard deviation eight. Scaling moderates early softmax saturation. Trained features may violate these simplifying assumptions.

## 4. Why is caching every tail's final state inaccurate?

In a cross-encoder the representation of a tail depends on the head and relation in the same sequence.

### What changes if the negative triple is also true?

The loss then pushes a plausible fact downward. Filter known training positives and treat unknown triples with care.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Sequence length | retained description text | loses distinguishing details | expensive attention |

**Strength.** Uses information absent from entity IDs.

**Assumptions and limitations.** Text can leak a target or be ambiguous. A high score is sensitive to the negative construction.

**Time and space.** One dense layer costs $O(L^2d+Ld^2)$ work and $O(L^2+Ld)$ activations for fixed head count. Multiply work by candidate count for exhaustive scoring.

## 6. Experiment

Use a small attention pool and fit only its logistic head on supplied synthetic span features. Inspect how the same head responds to different tails.

<details>
<summary>Worked solution</summary>

The head should lower the loss. The demonstration isolates pooling and classification without pretrained language weights.

</details>

## 7. Problem set

1. Why is caching every tail's final state inaccurate?
2. What changes if the negative triple is also true?
3. Use a small attention pool and fit only its logistic head on supplied synthetic span features. Inspect how the same head responds to different tails.

[Open the problem set](../notebooks/15_kgbert.ipynb) · [DistMult](../notes/13_distmult.md) · [Knowledge Graph Embeddings for Question Answering](../notes/16_kge_qa.md)

Further reading · [KGBERT](https://arxiv.org/abs/1909.03193)

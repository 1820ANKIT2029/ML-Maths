# 07.2j · BERT-Based Contextual Embeddings

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/18_contextual_embeddings.md) · [Lecture](../lectures/18_contextual_embeddings.md) · [Notebook](../notebooks/18_contextual_embeddings.ipynb)

**Syllabus coverage.** Contextual Embeddings (BERT-based)

## 1. How can “bank” mean a river edge in one sentence and a financial institution in another?

A BERT encoder updates each token using the surrounding sentence. The initial token ID can stay fixed while attention changes the information incorporated from its neighbors.

![subword input → query and key scores → contextual rows → pool word pieces](../diagrams/18_contextual_embeddings.svg)

Split words into model tokens and add positions. Contextualize the complete sequence and decide whether the downstream task needs individual subwords, complete words or one pooled sentence vector.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $Q,K$ | T by d query and key rows |
| $V$ | T by h values |
| $M$ | padding mask |
| $P$ | word by token averaging matrix |
| $A,H$ | T by T attention weights and T by h contextual values |
| $Z$ | one pooled feature row per word |

$$
A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt d+M),\qquad H=AV\tag{1}
$$

A real token may attend on either side. Set padding-key scores to negative infinity before normalization. For a word split across several pieces, assign each piece reciprocal piece count in its word row.

$$
Z=PH=(PA)V,\qquad Z_{i:}=\sum_j(PA)_{ij}V_{j:}\tag{2}
$$

Assume each attention row has a visible key and each pooled word has at least one piece. Then $(PA)\mathbf1=P(A\mathbf1)=P\mathbf1=\mathbf1$. This linear identity describes one head with fixed attention. The complete encoder also applies residuals, normalization and nonlinear feed-forward layers.

## 3. A worked example

Use **Context weights** as the left matrix and **Sense cues** as the right. Predict the shape of **Bank contexts** and compute the top-left entry.

![Context weights times Sense cues gives Bank contexts](../diagrams/matrix/18_contextual_embeddings.svg)

$$
\begin{bmatrix}4/5&1/5\\1/5&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}4/5&1/5\\1/5&4/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (1/5)(0)=4/5$. The first sentence emphasizes the river cue and the second the financial cue. Their dot product is 0.32 despite the shared token identity.

## 4. Can pooling overlap itself bias a word vector?

Giving a three-piece word three times the weight of a single-piece word changes a sentence mean. Average within words first if each word should have equal influence.

### Why can zero padding still distort a mean?

Two tokens with scalar features two and four average to three. Appending two zero padding rows and dividing by four gives 1.5. Use $\sum_i m_i h_i/\sum_i m_i$ with validity indicators $m_i$ and positive total mask.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Layer choice | context depth | weak disambiguation | pretraining-specific features |

**Strength.** Context separates multiple senses.

**Assumptions and limitations.** Pooling must exclude padding. Raw token vectors need validation before sentence retrieval.

**Time and space.** A dense head costs $O(T^2(d+h))$ and explicit scores occupy $O(T^2)$ memory.

## 6. Experiment

Vary attention to the two cues and compare the cosine of two reversed mixtures.

<details>
<summary>Interpret the diagnostic</summary>

Equal mixtures must coincide. Pure opposing cues in this example are orthogonal.

</details>

## 7. Problem set

1. Can pooling overlap itself bias a word vector?
2. Use **Context weights** as the left matrix and **Sense cues** as the right. Predict the shape of **Bank contexts** and compute the top-left entry.
3. Vary attention to the two cues and compare the cosine of two reversed mixtures.

[Open the problem set](../notebooks/18_contextual_embeddings.ipynb) · [ELMo](../notes/17_elmo.md) · [Masked Language Modeling](../notes/19_masked_lm.md)

Further reading · [BERT](https://arxiv.org/abs/1810.04805)

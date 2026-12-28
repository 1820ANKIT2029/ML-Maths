# 06.4d · Encoder-Only Transformers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/36_encoders.md) · [Full lecture](../lectures/36_encoders.md) · [Problem set](../notebooks/36_encoders.ipynb)

**Syllabus coverage.** Encoder-Only (BERT, RoBERTa, ALBERT, ELECTRA, DeBERTa v1-v3, ModernBERT)

## 1. How can a token use evidence on both sides without simply copying its answer?

A missing noun can be inferred from its article and the verb that follows it. If its original embedding remains visible, prediction may become trivial.

Encoder-only transformers contextualize each input position using allowed left and right context. Pretraining specifies which information must be reconstructed or detected.

![corrupt tokens → bidirectional layers → select positions → predict labels](../diagrams/36_encoders.svg)

## 2. Mathematical formulation

Hide or replace selected input tokens, contextualize the corrupted sequence and compare vocabulary predictions with the original words at supervised positions.

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d contextual rows |
| $M$ | k by n selector |
| $W$ | d by vocabulary matrix |
| $Y$ | k target distributions |
| $Z,P$ | selected logits and token probabilities |

$$
Z=MHW,\qquad P=\operatorname{softmax}_{\rm row}(Z)\tag{1}
$$

Choose $k>0$ training positions and corrupt the input according to the pretraining rule. The selector extracts only the corresponding output rows. Padding positions must be excluded.

$$
L=-\frac1k\sum_{i,j}Y_{ij}\log P_{ij},\qquad \nabla_H L=M^\top(P-Y)W^\top/k\tag{2}
$$

For normalized targets let $G=(P-Y)/k$ be the logit gradient. Since $dZ=M\,dH\,W$, cyclically permuting the factors in $\operatorname{tr}(G^\top M\,dH\,W)$ gives $\operatorname{tr}((M^\top GW^\top)^\top dH)$. The selector transpose scatters errors to the prediction positions. Attention then propagates gradients to context tokens even if those tokens have no direct loss.

**Key assumptions.** The pretraining target must remain available outside the corrupted input. Padding positions do not count toward the supervised-token denominator.

#### What is the model asked to recover?

**BERT** predicts masked tokens and originally included next-sentence prediction. **RoBERTa** uses dynamic masking and drops that sentence objective. **[ALBERT](https://arxiv.org/abs/1909.11942)** shares parameters across layers and factors the vocabulary embedding into two narrower matrices. A vocabulary of size $V$ and hidden width $d$ then need $Ve+ed$ embedding weights at intermediate width $e$, compared with $Vd$.

**ELECTRA** trains a discriminator at all eligible positions. Let $r_i=1$ when the observed token differs from the original and $q_i$ be its predicted replacement probability.

$$
L_{\rm det}=-\frac1n\sum_{i=1}^n[r_i\log q_i+(1-r_i)\log(1-q_i)].\tag{3}
$$

A generator that guesses the original word leaves $r_i=0$. **[DeBERTa](https://arxiv.org/abs/2006.03654)** separates content and relative position representations. v2 adds local convolution and [v3](https://arxiv.org/abs/2111.09543) adopts replaced-token detection. **[ModernBERT](https://arxiv.org/abs/2412.13663)** combines rotary positions with alternating local and global attention.

## 3. A worked example

Find entry $(1,1)$ of **Selected states** by pairing the first row of **Selector** with the first column of **Context rows**. Predict the output shape first.

![Selector times Context rows gives Selected states.](../diagrams/matrix/36_encoders.svg)

$$
\begin{bmatrix}0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\2&1\\0&3\end{bmatrix}=\begin{bmatrix}2&1\\0&3\end{bmatrix}\tag{4}
$$

The first entry is $(0)(1) + (1)(2) + (0)(0)=2$. The two prediction rows are $(2,1)$ and $(0,3)$. The unselected row can still influence their contextual features.

## 4. Is masking a word the same as masking an attention edge?

Replacing a token hides its identity while its position can read context. An attention mask removes a permitted path between two positions. A padding mask and a masked-word training target therefore have different roles.

### What is the gradient at a token with no direct target?

Suppose $M$ selects rows 1 and 3 from a sequence of length three. Let $G$ be the two rows of prediction errors after the output projection has been differentiated.

$$
M^\top G=\begin{bmatrix}G_1\\0\\G_2\end{bmatrix}.\tag{5}
$$

The second row of the final representation has zero direct gradient. Earlier token 2 can still supply values or keys to the two supervised positions, so its embedding can change.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Corruption rate | fraction of learning targets | few gradients | too little context |

**Strength.** Context on both sides aids understanding.

**Limitation.** Outputs can depend on future tokens.

**Time and space.** Dense attention on $n$ tokens costs $O(n^2d)$ and the selected vocabulary head costs $O(kdV)$ for $V$ classes.

## 6. Experiment

Compute a masked-word gradient and perturb the contextual row omitted by the selector. Then allow upstream mixing.

<details>
<summary>Interpret the result</summary>

Perturbing an unselected final row has no effect on the head. Mixing before selection changes this result.

</details>

## 7. Problem set

1. Is masking a word the same as masking an attention edge?
2. Find entry $(1,1)$ of **Selected states** by pairing the first row of **Selector** with the first column of **Context rows**. Predict the output shape first.
3. Compute a masked-word gradient and perturb the contextual row omitted by the selector. Then allow upstream mixing.

[Work through the calculations](../notebooks/36_encoders.ipynb) · [Attention Mechanisms](../notes/33_attention.md) · [Masked Transformer Autoencoders](../notes/41_masked_autoencoders.md)

Further reading · [Research paper · arXiv 1810.04805](https://arxiv.org/abs/1810.04805)

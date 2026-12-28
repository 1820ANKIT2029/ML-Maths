# 06.4f · Encoder–Decoder Transformers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/38_encoder_decoder.md) · [Full lecture](../lectures/38_encoder_decoder.md) · [Problem set](../notebooks/38_encoder_decoder.ipynb)

**Syllabus coverage.** Encoder-Decoder (Original Transformer, T5/T5v1.1/Flan-T5, BART, mT5/mBART)

## 1. How can the output read the entire input while hiding its own future?

A translator can inspect the complete source sentence. It must predict a target word before seeing the target suffix.

An encoder–decoder uses a bidirectional source representation and a causal target decoder linked by cross-attention.

![source memory → target prefix → cross-attention → target logits](../diagrams/38_encoder_decoder.svg)

## 2. Mathematical formulation

Encode the source once. At each target step, use the current decoder state to retrieve source information and predict the next target token.

| Symbol | Meaning and shape |
|---|---|
| $H$ | m source rows |
| $D$ | n decoder rows |
| $W_Q,W_K,W_V$ | projections |
| $d$ | key width |
| $Y$ | target sequence |
| $C$ | decoder contexts, one per target row |
| $X,y_t$ | source sequence and current target token |

$$
C=\operatorname{softmax}_{\rm row}((DW_Q)(HW_K)^\top/\sqrt d)HW_V\tag{1}
$$

The score matrix is $n$ by $m$. Target rows query source columns, so a triangular target mask is unnecessary on this matrix. Exclude source padding. Causal masking is still needed inside target self-attention.

$$
\log p(Y\mid X)=\sum_t\log p(y_t\mid y_{<t},H(X))\tag{2}
$$

Given source $X$, teacher forcing feeds the true target prefix while generation uses its own previous output. Reuse the source keys and values across decoding steps.

**Key assumptions.** The source can be fully observed, while the target must be restricted to its prefix. Apply distinct masks for source padding and target causality.

#### Hold cross-attention fixed and change the target

The **original Transformer** learns translation from paired source and target sequences. **T5** replaces spans with distinct sentinels and asks the decoder for the missing spans in order. **T5 v1.1** changes the feed-forward block to a gated variant. **[Flan-T5](https://arxiv.org/abs/2210.11416)** further trains on instruction-formatted tasks. **BART** corrupts a document and reconstructs the complete original. **mT5** and **mBART** extend these respective ideas to multilingual data.

If the original sentence is “birds fly over water” and “fly over” disappears, a span target consists of a sentinel, the two missing words and an end marker. Full denoising predicts all four words. In both cases every target query can attend to every unpadded source position.

## 3. A worked example

Find entry $(1,1)$ of **Target contexts** by pairing the first row of **Source weights** with the first column of **Source values**. Predict the output shape first.

![Source weights times Source values gives Target contexts.](../diagrams/matrix/38_encoder_decoder.svg)

$$
\begin{bmatrix}3/4&1/4&0\\0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\6\\8\end{bmatrix}=\begin{bmatrix}3\\7\end{bmatrix}\tag{3}
$$

The first entry is $(3/4)(2) + (1/4)(6) + (0)(8)=3$. Two target positions pool three source values into 3 and 7. Their different attention distributions act as soft alignments.

## 4. What does the source receive during backpropagation through values?

For fixed attention weights $A$ and output gradient $G$, differentiating $C=AV$ gives $\nabla_V L=A^\top G$. Each source row collects credit from every querying target. Since $A\mathbf1_m=\mathbf1_n$, the signed sums satisfy $\mathbf1_m^\top A^\top G=\mathbf1_n^\top G$. The value path to $H$ contributes $A^\top G W_V^\top$. A separate path also flows through the keys.

### When is cross-attention indifferent to source order?

Let $P$ be a permutation matrix and reorder keys, values and any source padding mask together after encoding. Write $S$ for the original target–source scores.

$$
\operatorname{softmax}_{\rm row}(SP^\top)PV=\operatorname{softmax}_{\rm row}(S)P^\top PV=AV.\tag{4}
$$

Here $A$ is the original attention matrix. Permuting raw words before positional encoding is a different intervention because the contextual representations can change.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Source truncation length | available evidence | missing context | padding and memory |

**Strength.** Allows different input and output lengths.

**Limitation.** Teacher-forced quality can hide generation errors.

**Time and space.** Cross-attention costs $O(nmd)$ time and $O(nm)$ materialized scores per head.

## 6. Experiment

Sharpen the alignment distribution by lowering temperature. Compare contexts and verify that total gradient mass is conserved.

<details>
<summary>Interpret the result</summary>

Row normalization makes the backward sum equal the sum of incoming gradients for the fixed value path.

</details>

## 7. Problem set

1. What does the source receive during backpropagation through values?
2. Find entry $(1,1)$ of **Target contexts** by pairing the first row of **Source weights** with the first column of **Source values**. Predict the output shape first.
3. Sharpen the alignment distribution by lowering temperature. Compare contexts and verify that total gradient mass is conserved.

[Work through the calculations](../notebooks/38_encoder_decoder.ipynb) · [Encoder-Only Transformers](../notes/36_encoders.md) · [Decoder-Only Transformers](../notes/37_decoders.md)

Further reading · [Research paper · arXiv 1910.10683](https://arxiv.org/abs/1910.10683)

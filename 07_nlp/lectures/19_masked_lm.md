# 07.3a · Masked Language Modeling

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/19_masked_lm.md) · [Lecture](../lectures/19_masked_lm.md) · [Notebook](../notebooks/19_masked_lm.ipynb)

**Syllabus coverage.** MLM

## 1. Why can a model use both sides of a missing word?

Masked language modeling (MLM) hides or corrupts selected tokens and predicts their originals. In “the crane lifted a [MASK]”, the surrounding words help resolve the missing noun.

![select targets → corrupt input → encode both sides → score originals](../diagrams/19_masked_lm.svg)

Select training targets before corrupting the input. Encode the full corrupted sentence, gather selected hidden rows and compare those predictions with the original token IDs.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | T by d corrupted sequence states |
| $M$ | m by T selected rows |
| $W$ | d by V vocabulary map |
| $Y$ | m by V original labels |
| $P$ | predictions |
| $Z$ | selected logits |
| $m,T,V$ | selected position count, sequence length and vocabulary size |
| $L$ | mean masked-token loss |

$$
Z=MHW,\quad P=\operatorname{softmax}_{\rm row}(Z),\quad L=-\langle Y,\log P\rangle_F/m\tag{1}
$$

Write each loss as the log normalizer minus the target logit. Differentiation gives $(P-Y)/m$. The transpose of the selector scatters these derivatives back to the original positions.

$$
\nabla_H L=M^\top(P-Y)W^\top/m\tag{2}
$$

Unselected final rows receive no direct loss. Earlier attention still sends gradients to context words. Original BERT selects about 15 percent of positions, replacing most selected tokens by a mask and some by random or unchanged tokens.

## 3. A worked example

Use **Selector** as the left matrix and **States** as the right. Predict the shape of **Target state** and compute the top-left entry.

![Selector times States gives Target state](../diagrams/matrix/19_masked_lm.svg)

$$
\begin{bmatrix}0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&2\\1&1\end{bmatrix}=\begin{bmatrix}0&2\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(0) + (0)(1)=0$. Only row two enters the prediction head. The uncorrupted token label is held separately.

## 4. Does masking a token remove its attention row?

No. A replacement symbol still has a query that can collect information from other positions. Removing that row would discard the prediction site.

### How many tokens actually become mask symbols?

At a target selection rate of 0.15 and mask replacement probability 0.8, a sequence of 100 eligible tokens has expected mask replacements $100(0.15)(0.8)=12$. The expected number of prediction targets is still 15.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Selection rate | number of targets | little supervision | context destroyed |

**Strength.** Both directions help infer missing content.

**Assumptions and limitations.** Exclude padding and retain at least one selected target.

**Time and space.** Selected logits cost $O(mdV)$ work and $O(mV)$ space after encoding.

## 6. Experiment

Compare a direct row selector with a context mixer followed by selection. Perturb the first input row.

<details>
<summary>Interpret the diagnostic</summary>

Only the mixed path should respond to an unselected neighbor.

</details>

## 7. Problem set

1. Does masking a token remove its attention row?
2. Use **Selector** as the left matrix and **States** as the right. Predict the shape of **Target state** and compute the top-left entry.
3. Compare a direct row selector with a context mixer followed by selection. Perturb the first input row.

[Open the problem set](../notebooks/19_masked_lm.ipynb) · [BERT-Based Contextual Embeddings](../notes/18_contextual_embeddings.md) · [Causal Language Modeling](../notes/20_causal_lm.md)

Further reading · [BERT](https://arxiv.org/abs/1810.04805)

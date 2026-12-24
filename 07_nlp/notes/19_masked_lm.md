# 07.3a · Masked Language Modeling

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/19_masked_lm.md) · [Lecture](../lectures/19_masked_lm.md) · [Notebook](../notebooks/19_masked_lm.ipynb)

### 1. The Big Picture (What & Why)

**Why can a model use both sides of a missing word?**

Masked language modeling (MLM) hides or corrupts selected tokens and predicts their originals. In “the crane lifted a [MASK]”, the surrounding words help resolve the missing noun.

### 2. How It Works (Intuition & Algorithm)

~~~text
select targets
   |
   +--> corrupt input
   |
   +--> encode both sides
   |
   +--> score originals
~~~

Select training targets before corrupting the input. Encode the full corrupted sentence, gather selected hidden rows and compare those predictions with the original token IDs.

### 3. Visual / Diagram

![select targets → corrupt input → encode both sides → score originals](../diagrams/19_masked_lm.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Use **Selector** as the left matrix and **States** as the right. Predict the shape of **Target state** and compute the top-left entry.

![Selector times States gives Target state](../diagrams/matrix/19_masked_lm.svg)

$$
\begin{bmatrix}0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&2\\1&1\end{bmatrix}=\begin{bmatrix}0&2\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(0) + (0)(1)=0$. Only row two enters the prediction head. The uncorrupted token label is held separately.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Selection rate | number of targets | little supervision | context destroyed |

**Strength.** Both directions help infer missing content.

**Assumptions and limitations.** Exclude padding and retain at least one selected target.

**Time and space.** Selected logits cost $O(mdV)$ work and $O(mV)$ space after encoding.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare a direct row selector with a context mixer followed by selection. Perturb the first input row.

**Sanity check.** Only the mixed path should respond to an unselected neighbor.

[Open the problem set](../notebooks/19_masked_lm.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does masking a token remove its attention row?**

<details>
<summary>Worked answer</summary>

No. A replacement symbol still has a query that can collect information from other positions. Removing that row would discard the prediction site.

</details>

**Related topics.** [BERT-Based Contextual Embeddings](../notes/18_contextual_embeddings.md) · [Causal Language Modeling](../notes/20_causal_lm.md)

Further reading · [BERT](https://arxiv.org/abs/1810.04805)

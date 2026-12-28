# 07.2a · One-Hot Encoding

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_one_hot.md) · [Lecture](../lectures/09_one_hot.md) · [Notebook](../notebooks/09_one_hot.ipynb)

**Syllabus coverage.** One-Hot

## 1. What does a vocabulary index mean geometrically?

Assign one coordinate to each vocabulary item. Turning “cat” into a unit vector avoids inventing numerical order between word IDs. Distinct words are equally far apart until the model learns a representation.

![word IDs → indicator rows → select weights → class scores](../diagrams/09_one_hot.svg)

Freeze an ordered vocabulary, assign IDs and keep a policy for unseen words. A single active coordinate selects the relevant row directly, so an implementation can skip storing dense indicators.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $V$ | vocabulary size |
| $e_i$ | unit column for word i |
| $X$ | T by V token indicators |
| $W$ | V by K score matrix |
| $Z$ | token scores |
| $i_t$ | vocabulary index at position t |
| $G$ | T by K derivative of the loss in the logits |

$$
Z=XW,\qquad Z_{tk}=\sum_{j=1}^V X_{tj}W_{jk}=W_{i_t k}\tag{1}
$$

Only the observed ID $i_t$ survives the sum. Since the same word may occur repeatedly, a change to one row of $W$ affects all positions with that ID. Write $G$ for the derivative of loss $L$ in $Z$.

$$
\nabla_W L=X^\top G,\qquad (\nabla_W L)_{j:}=\sum_{t:i_t=j}G_{t:}\tag{2}
$$

The transpose accumulates all matching gradient rows. A vocabulary item absent from the batch receives zero data gradient for an untied lookup table.

## 3. A worked example

Use **Indicators** as the left matrix and **Score table** as the right. Predict the shape of **Scores** and compute the top-left entry.

![Indicators times Score table gives Scores](../diagrams/matrix/09_one_hot.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\\1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&1\\1&1\end{bmatrix}=\begin{bmatrix}2&0\\0&1\\2&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(0) + (0)(1)=2$. The first and last rows match because the same word appears twice.

## 4. Why can cosine similarity miss synonyms?

Two distinct one-hot vectors occupy different coordinates, so their dot product is zero and each norm is one. Their squared distance is $1+1-2(0)=2$, regardless of meaning.

### Can vocabulary IDs be permuted safely?

Relabel columns by permutation $P$ and relabel the weight rows by $P^\top$. Then $(XP)(P^\top W)=XW$ because $PP^\top=I$. Changing IDs alone sends words to the wrong vectors.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Vocabulary cap | stored words | many unknowns | large table |

**Strength.** Lookup is exact and easy to interpret.

**Assumptions and limitations.** An unknown bucket makes unseen words indistinguishable. Freeze the training vocabulary.

**Time and space.** Gathering $T$ vectors costs $O(TK)$ time and $O(VK)$ table space.

## 6. Experiment

Accumulate a unit error for each score. Compare scatter addition by word ID against the matrix gradient.

<details>
<summary>Interpret the diagnostic</summary>

The repeated token receives twice the error of the second token.

</details>

## 7. Problem set

1. Why can cosine similarity miss synonyms?
2. Use **Indicators** as the left matrix and **Score table** as the right. Predict the shape of **Scores** and compute the top-left entry.
3. Accumulate a unit error for each score. Compare scatter addition by word ID against the matrix gradient.

[Open the problem set](../notebooks/09_one_hot.ipynb) · [Bag of Words](../notes/10_bag_of_words.md) · [Word2Vec](../notes/14_word2vec.md)

Further reading · [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)

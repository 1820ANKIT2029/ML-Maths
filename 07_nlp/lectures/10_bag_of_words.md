# 07.2b · Bag of Words

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_bag_of_words.md) · [Lecture](../lectures/10_bag_of_words.md) · [Notebook](../notebooks/10_bag_of_words.ipynb)

**Syllabus coverage.** BoW

## 1. What survives when we forget word order?

A bag of words counts how often each vocabulary item appears in a document. These sparse rows are a useful baseline for topic classification and retrieval.

![token rows → document assignment → sum by term → linear scores](../diagrams/10_bag_of_words.svg)

Split documents before building vocabulary. Assign one row per document and increment the column for each recognized occurrence. Fit the classifier on these training counts.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | T token indicators by V terms |
| $D$ | n by T document membership |
| $C$ | n by V counts |
| $w$ | V term weights |
| $b$ | scalar bias |
| $i_t$ | vocabulary index of token t |
| $z,p_i$ | document scores and probability of the positive class for document i |

$$
C=DX,\qquad z=Cw+b\mathbf1\tag{1}
$$

For document $i$, expand its score by substituting the count of each word. Each occurrence contributes its word weight, so the order within a document disappears.

$$
z_i=b+\sum_t D_{it} w_{i_t},\qquad p_i=\sigma(z_i)\tag{2}
$$

Here $i_t$ is the token ID and $\sigma$ the logistic sigmoid. Fit weights by binary cross entropy on labeled training documents. A permutation inside a document leaves the prediction unchanged.

## 3. A worked example

Use **Membership** as the left matrix and **Word indicators** as the right. Predict the shape of **Document counts** and compute the top-left entry.

![Membership times Word indicators gives Document counts](../diagrams/matrix/10_bag_of_words.svg)

$$
\begin{bmatrix}1&1&1&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\1&0\\0&1\end{bmatrix}=\begin{bmatrix}2&1\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(0) + (1)(1) + (0)(0)=2$. The first document contains word one twice and word two once. The second contains only word two.

## 4. How does duplication affect a prediction?

Repeating every word doubles $Cw$ but leaves the bias fixed. Normalizing each nonempty row by its token count removes this effect.

### What does length normalization remove?

The count rows $(2,1)$ and $(4,2)$ yield identical relative frequencies $(2/3,1/3)$. Normalization makes the representation invariant to exact repetition but also loses evidence that one document contains twice as many observations.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum document frequency | rare terms retained | noisy features | rare clues vanish |

**Strength.** Sparse scoring is inexpensive.

**Assumptions and limitations.** A bag cannot distinguish “dogs chase cats” from the reverse. Check order-sensitive pairs.

**Time and space.** Counting takes expected $O(T)$ time and storage proportional to nonzero counts plus vocabulary.

## 6. Experiment

Train a bag-of-words classifier on opposite word orders and compare reversed validation examples.

<details>
<summary>Interpret the diagnostic</summary>

Matching probability curves expose the lost order. Inspect the vocabulary learned from training only.

</details>

## 7. Problem set

1. How does duplication affect a prediction?
2. Use **Membership** as the left matrix and **Word indicators** as the right. Predict the shape of **Document counts** and compute the top-left entry.
3. Train a bag-of-words classifier on opposite word orders and compare reversed validation examples.

[Open the problem set](../notebooks/10_bag_of_words.ipynb) · [N-grams](../notes/11_ngrams.md) · [TF-IDF](../notes/12_tfidf.md)

Further reading · [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)

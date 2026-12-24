# 07.2b · Bag of Words

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_bag_of_words.md) · [Lecture](../lectures/10_bag_of_words.md) · [Notebook](../notebooks/10_bag_of_words.ipynb)

### 1. The Big Picture (What & Why)

**What survives when we forget word order?**

A bag of words counts how often each vocabulary item appears in a document. These sparse rows are a useful baseline for topic classification and retrieval.

### 2. How It Works (Intuition & Algorithm)

~~~text
token rows
   |
   +--> document assignment
   |
   +--> sum by term
   |
   +--> linear scores
~~~

Split documents before building vocabulary. Assign one row per document and increment the column for each recognized occurrence. Fit the classifier on these training counts.

### 3. Visual / Diagram

![token rows → document assignment → sum by term → linear scores](../diagrams/10_bag_of_words.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Use **Membership** as the left matrix and **Word indicators** as the right. Predict the shape of **Document counts** and compute the top-left entry.

![Membership times Word indicators gives Document counts](../diagrams/matrix/10_bag_of_words.svg)

$$
\begin{bmatrix}1&1&1&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\1&0\\0&1\end{bmatrix}=\begin{bmatrix}2&1\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(0) + (1)(1) + (0)(0)=2$. The first document contains word one twice and word two once. The second contains only word two.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum document frequency | rare terms retained | noisy features | rare clues vanish |

**Strength.** Sparse scoring is inexpensive.

**Assumptions and limitations.** A bag cannot distinguish “dogs chase cats” from the reverse. Check order-sensitive pairs.

**Time and space.** Counting takes expected $O(T)$ time and storage proportional to nonzero counts plus vocabulary.

### 6. Practical Checks & Companion Notebook

**Experiment.** Train a bag-of-words classifier on opposite word orders and compare reversed validation examples.

**Sanity check.** Matching probability curves expose the lost order. Inspect the vocabulary learned from training only.

[Open the problem set](../notebooks/10_bag_of_words.ipynb)

### 7. Interview / Exam One-Liners & Connections

**How does duplication affect a prediction?**

<details>
<summary>Worked answer</summary>

Repeating every word doubles $Cw$ but leaves the bias fixed. Normalizing each nonempty row by its token count removes this effect.

</details>

**Related topics.** [N-grams](../notes/11_ngrams.md) · [TF-IDF](../notes/12_tfidf.md)

Further reading · [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)

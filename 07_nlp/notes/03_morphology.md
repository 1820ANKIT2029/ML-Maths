# 07.1c · Stemming and Lemmatization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_morphology.md) · [Lecture](../lectures/03_morphology.md) · [Notebook](../notebooks/03_morphology.ipynb)

### 1. The Big Picture (What & Why)

**When should two surface forms share a feature?**

Stemming strips or rewrites endings. Lemmatization uses vocabulary and grammatical context to recover a dictionary form. “Saw” may name a tool or be the past of “see”.

### 2. How It Works (Intuition & Algorithm)

~~~text
surface forms
   |
   +--> infer word class
   |
   +--> map to base
   |
   +--> pool counts
~~~

Choose a language-specific rule or analyze the word in context, then map each occurrence to its base form. Pool only after disambiguating forms whose meanings depend on grammar.

### 3. Visual / Diagram

![surface forms → infer word class → map to base → pool counts](../diagrams/03_morphology.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by V surface counts |
| $M$ | V by K mapping |
| $Y$ | n by K normalized counts |
| $w$ | K feature weights |
| $V,K$ | number of surface forms and base forms |

$$
Y_{ik}=\sum_j X_{ij}M_{jk},\qquad Y=XM\tag{1}
$$

For a deterministic map each row has one unit entry. For an ambiguous word first expand the input type to a word and part-of-speech pair. Otherwise every occurrence must share one mapping.

$$
Y\mathbf1=X(M\mathbf1)=X\mathbf1,\qquad Yw=X(Mw)\tag{2}
$$

The first identity preserves token totals. The second ties the effective classifier weights of forms mapped to the same lemma. This restriction can reduce variance when the forms carry similar evidence. It can introduce bias when they require different weights.

#### Worked example

Use **Forms** as the left matrix and **Lemma map** as the right. Predict the shape of **Lemma counts** and compute the top-left entry.

![Forms times Lemma map gives Lemma counts](../diagrams/matrix/03_morphology.svg)

$$
\begin{bmatrix}2&1&0\\0&1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\1&0\\0&1\end{bmatrix}=\begin{bmatrix}3&0\\1&2\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (1)(1) + (0)(0)=3$. The first two columns represent run and runs. After pooling, the first document contributes three uses of run. The last column, walk, stays separate.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rule strength | forms grouped | sparse variants | unrelated forms merge |

**Strength.** Pooling helps when inflections are rare.

**Assumptions and limitations.** Preserve context for ambiguous forms and keep a validation list of irregular words.

**Time and space.** Mapping $T$ tagged tokens with a dictionary takes expected $O(T)$ time and $O(V)$ storage, excluding tagging.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare similarity before and after merging inflections, then collapse every term as a negative control.

**Sanity check.** Full collapse forces nonempty rows to cosine one even when their content differs.

[Open the problem set](../notebooks/03_morphology.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can the original counts be reconstructed?**

<details>
<summary>Worked answer</summary>

The row $(1,-1,0)$ times the map is zero. Thus moving one occurrence from runs to run leaves the same output whenever both original counts remain nonnegative.

</details>

**Related topics.** [Stopword Removal](../notes/02_stopwords.md) · [Part-of-Speech Tagging](../notes/04_pos_tagging.md)

Further reading · [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)

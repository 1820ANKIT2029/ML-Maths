# 12.7c · Text Features and TF–IDF

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/19_text_features.md) · [Lecture](../lectures/19_text_features.md) · [Notebook](../notebooks/19_text_features.ipynb)

**Syllabus coverage.** Text Features (9)

## 1. Why can one rare term outweigh several common words?

A document vector should emphasize informative differences. Term frequency times inverse document frequency (TF–IDF) discounts words shared by most documents while preserving a sparse representation.

![Text Features and TF–IDF · A term found everywhere has weight one under this convention. A term seen only once has a larger multiplier.](../diagrams/19_text_features.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $F$ | document by term counts |
| $n$ | training document count |
| $d_j$ | documents containing j |
| $w_j$ | inverse frequency |
| $Z$ | weighted rows |

$$
d_j=\sum_i\mathbf1[F_{ij}>0],\qquad w_j=1+\log\frac{1+n}{1+d_j},\quad Z=F\operatorname{diag}(w)\tag{1}
$$

The added ones smooth small counts. Increasing document frequency increases the denominator, reducing the weight. Divide each nonzero row by its Euclidean norm to compare direction instead of length.

$$
D_{ii}=\|Z_{i:}\|_2,\qquad K=(D^{-1}Z)(D^{-1}Z)^\top\tag{2}
$$

For nonzero rows the entries are cosine similarities. For an empty row set its inverse scaling entry to zero. The resulting zero dot products are a convention because its cosine is undefined. Keep document frequencies and any learned embeddings isolated from evaluation data.

## 3. A worked example

Multiply **Counts** by **Illustrative weights**. Predict the shape of **Weighted terms** and compute its top-left entry.

![Counts times Illustrative weights gives Weighted terms](../diagrams/matrix/19_text_features.svg)

$$
\begin{bmatrix}2&1\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&2\end{bmatrix}=\begin{bmatrix}2&2\\1&0\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (1)(0)=2$. The chosen weight two makes the rare term contribute as much as two common occurrences in document one. Fitting the displayed smoothed IDF to just these two rows instead gives $1+\log(3/2)$ for that term. The diagram and product illustrate separate corpora.

### What happens when a document is duplicated internally?

Double every count and hold IDF fixed.

$$
2z/\|2z\|=z/\|z\|\tag{4}
$$

Ordinary L2-normalized TF–IDF stays fixed. Sublinear frequency weighting changes this property.

## 4. Why distinguish document and term frequency?

Repeating a word already present in a document increases its count but leaves its document frequency unchanged.

### How can a misspelled token still match?

Character n-grams retain shared substrings.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| N-gram range | phrase span | misses order | sparse vocabulary |

**Strength.** Sparse vectors work well with linear classifiers.

**Assumptions and limitations.** Very rare identifiers can memorize examples.

**Time and space.** For M nonzero counts, weighting takes $O(M)$ time and sparse storage plus one weight per term.

| Method or check | How to use it |
|---|---|
| **Bag of words** | Count occurrences. |
| **Binary indicators** | Ignore repetitions. |
| **TF–IDF** | Downweight common terms. |
| **Word n-grams** | Keep local word order. |
| **Character n-grams** | Handle spelling variants. |
| **Hashing** | Bound vocabulary storage. |
| **Static embeddings** | Pool token vectors. |
| **Contextual embeddings** | Represent meaning using surrounding tokens. |
| **Style statistics** | Count length, digits or punctuation. |

## 6. Experiment

Fit TF–IDF on three documents, transform new text and compute cosine similarities.

<details>
<summary>Worked solution</summary>

The rare training token should receive a larger IDF. Unknown-only text becomes zero.

</details>

## 7. Problem set

1. Why distinguish document and term frequency?
2. How can a misspelled token still match?
3. Fit TF–IDF on three documents, transform new text and compute cosine similarities.

[Open the problem set](../notebooks/19_text_features.ipynb) · [Text Preprocessing](../notes/11_text_preprocessing.md) · [Projection and Feature Selection](../notes/25_reduction_selection.md)

Further reading · [Text](https://scikit-learn.org/stable/modules/feature_extraction.html)

# 07.2d · TF-IDF

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/12_tfidf.md) · [Lecture](../lectures/12_tfidf.md) · [Notebook](../notebooks/12_tfidf.ipynb)

**Syllabus coverage.** TF-IDF

## 1. Which terms distinguish one document from the collection?

TF-IDF gives less influence to words that occur almost everywhere. A rare word can reveal a topic even when a common word has a higher raw count.

![training documents → document frequency → scale columns → normalize rows](../diagrams/12_tfidf.svg)

Count the documents containing each training term. Convert those frequencies to rarity weights and scale the count columns. Normalize document and query rows identically before ranking.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $C$ | n by V counts |
| $df_j$ | documents containing term j |
| $w$ | V inverse-frequency weights |
| $X$ | weighted counts |
| $U$ | unit document rows |
| $S$ | n by n document cosine matrix |

$$
df_j=\sum_i\mathbf1[C_{ij}>0],\qquad w_j=1+\log\frac{n+1}{df_j+1}\tag{1}
$$

Use raw counts for term frequency. Right multiplication by a diagonal matrix scales term columns. Left multiplication by reciprocal row norms prevents a document from winning simply by repeating its entire contents.

$$
X=C\operatorname{diag}(w),\qquad U=\operatorname{diag}(\|X_{i:}\|_2^{-1})X,\quad S=UU^\top\tag{2}
$$

For nonzero rows $S$ is the cosine similarity matrix. Define the reciprocal scale as zero when $\|X_{i:}\|_2=0$. This leaves the empty row zero by convention, with its cosine mathematically undefined. Learn the vocabulary and weights inside each training fold, then reuse them unchanged for queries.

## 3. A worked example

Use **Counts** as the left matrix and **Example IDF** as the right. Predict the shape of **Weighted counts** and compute the top-left entry.

![Counts times Example IDF gives Weighted counts](../diagrams/matrix/12_tfidf.svg)

$$
\begin{bmatrix}2&1\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&2\end{bmatrix}=\begin{bmatrix}2&2\\1&0\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (1)(0)=2$. Illustrative weights make the first row $(2,2)$. Dividing by $\sqrt8$ makes its cosine with the second row $1/\sqrt2$.

## 4. What weight does a universal term get?

Substituting $df_j=n$ gives one for this smoothed convention. The unsmoothed $\log(n/df_j)$ convention would give zero.

### What does adding an unrelated document do?

With two training documents and one occurrence document, IDF is $1+\log(3/2)$. Adding a document without the term changes it to $1+\log(4/2)$. The increase $\log(4/3)$ occurs even though the original text did not change.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum frequency | terms eligible | typos dominate | rare names removed |

**Strength.** Weights adapt to the collection.

**Assumptions and limitations.** A validation document must not change training IDF. Inspect all-zero queries.

**Time and space.** Sparse scaling takes $O(m)$ time and $O(m+V)$ space with $m$ nonzero counts.

## 6. Experiment

Compute training IDF from indicator counts and compare a held-out query ranking with a fitted vectorizer.

<details>
<summary>Interpret the diagnostic</summary>

A term occurring in every training document should have weight one. An unseen query term adds no column.

</details>

## 7. Problem set

1. What weight does a universal term get?
2. Use **Counts** as the left matrix and **Example IDF** as the right. Predict the shape of **Weighted counts** and compute the top-left entry.
3. Compute training IDF from indicator counts and compare a held-out query ranking with a fitted vectorizer.

[Open the problem set](../notebooks/12_tfidf.ipynb) · [Bag of Words](../notes/10_bag_of_words.md) · [BM25](../notes/13_bm25.md)

Further reading · [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)

# 07.1b · Stopword Removal

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_stopwords.md) · [Lecture](../lectures/02_stopwords.md) · [Notebook](../notebooks/02_stopwords.ipynb)

**Syllabus coverage.** Stopword Removal

## 1. Can removing a common word reverse a prediction?

A stop list discards selected terms before indexing or classification. Removing “the” can reduce storage. Removing “not” makes “good” and “not good” identical in a count representation.

![training counts → select columns → project documents → compare scores](../diagrams/02_stopwords.svg)

Count each term once per document when estimating its document frequency. Freeze the selected columns, project every split in the same order and compare task accuracy before adopting the filter.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n documents by V counts |
| $S$ | V by k selector of retained terms |
| $w$ | V term weights |
| $I$ | V by V identity |
| $z$ | original scores |
| $z_{\rm keep}$ | scores after removing selected terms |
| $T,V,k$ | token count, original width and retained width |

$$
z=Xw,\qquad z_{\rm keep}=(XS)(S^\top w)\tag{1}
$$

A selector has distinct unit columns. Multiplying it by its transpose places a one on each retained coordinate. Subtract the projected score to isolate the discarded contribution.

$$
z-z_{\rm keep}=X(I-SS^\top)w\tag{2}
$$

For a fixed linear scorer this change vanishes exactly when the discarded contribution is zero. A model retrained after filtering can learn different weights. Validate the complete pipeline on unseen documents, especially negations.

## 3. A worked example

Use **Term counts** as the left matrix and **Keep good and the** as the right. Predict the shape of **Retained counts** and compute the top-left entry.

![Term counts times Keep good and the gives Retained counts](../diagrams/matrix/02_stopwords.svg)

$$
\begin{bmatrix}1&0&1\\1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&0\\0&1\end{bmatrix}=\begin{bmatrix}1&1\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0) + (1)(0)=1$. Columns mean good, not, the. The two projected rows coincide. No classifier receiving only these rows can separate the original meanings.

## 4. What is the best accuracy on two identical rows with opposite labels?

A deterministic classifier must give both the same prediction. Exactly one of the two is correct, giving 50 percent accuracy.

### Can filtering change cosine even if a classifier ignores the deleted term?

Take rows $(1,1)$ and $(1,0)$. Their cosine is $1/\sqrt2$. Dropping coordinate two yields cosine one. A classifier with weight $(1,0)$ gives each row score one both before and after deletion.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Frequency cutoff | terms removed above cutoff | useful words lost | little compression |

**Strength.** Filtering can reduce sparse storage.

**Assumptions and limitations.** Common words can carry polarity or syntax.

**Time and space.** A set lookup takes expected $O(T)$ total time for $T$ tokens and $O(V)$ space.

## 6. Experiment

Fit two sentiment features on training sentences. Remove negation in one version and compare validation accuracy.

<details>
<summary>Interpret the diagnostic</summary>

The balanced evaluation pairs differ only by negation. A collision bounds the attainable accuracy.

</details>

## 7. Problem set

1. What is the best accuracy on two identical rows with opposite labels?
2. Use **Term counts** as the left matrix and **Keep good and the** as the right. Predict the shape of **Retained counts** and compute the top-left entry.
3. Fit two sentiment features on training sentences. Remove negation in one version and compare validation accuracy.

[Open the problem set](../notebooks/02_stopwords.ipynb) · [Bag of Words](../notes/10_bag_of_words.md) · [Sentiment Analysis](../notes/47_sentiment.md)

Further reading · [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)

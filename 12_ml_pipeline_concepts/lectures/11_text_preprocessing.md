# 12.5d · Text Preprocessing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/11_text_preprocessing.md) · [Lecture](../lectures/11_text_preprocessing.md) · [Notebook](../notebooks/11_text_preprocessing.ipynb)

**Syllabus coverage.** Text Preprocessing (12 steps)

## 1. What information disappears when a document becomes tokens?

Removing punctuation can turn a product code into two words. Removing a negation changes sentiment. Start from the prediction task, then test each transformation against examples whose meaning must survive.

![Text Preprocessing · Training text defines the columns. An unfamiliar test word must follow the declared unknown-token policy.](../diagrams/11_text_preprocessing.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $V$ | training vocabulary size |
| $T$ | tokens after splitting |
| $H$ | T by V token indicators |
| $G$ | n by T document membership |
| $X$ | n by V count matrix |

$$
X=GH,\qquad X_{ij}=\sum_{t=1}^T G_{it}H_{tj}\tag{1}
$$

A row of H identifies a token's vocabulary index. An unknown token contributes zero under an ignore policy. Pooling loses order, which can be critical in phrases. Track how many evaluation tokens are unrepresented.

$$
r_{\rm OOV}=1-\frac{\mathbf1^\top X\mathbf1}{T}\tag{2}
$$

This ratio requires positive $T$, one document per position, one active vocabulary entry per known token and an all-zero row of $H$ for each ignored token. Thus the numerator counts known positions. An explicit unknown-token column must be excluded from this count. Fit vocabulary cutoffs on training documents. For pretrained encoders preserve their tokenizer and special-token conventions.

## 3. A worked example

Multiply **Membership** by **Token indicators**. Predict the shape of **Document counts** and compute its top-left entry.

![Membership times Token indicators gives Document counts](../diagrams/matrix/11_text_preprocessing.svg)

$$
\begin{bmatrix}1&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix}=\begin{bmatrix}1&1\\1&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(0) + (0)(1)=1$. The documents share the first token. Only the first document contains the second vocabulary term.

### How many adjacent bigrams exist?

A document has L ordered tokens. Each bigram starts at a position that has a successor.

$$
N_2=\max(L-1,0)\tag{4}
$$

For three tokens, two adjacent pairs survive. Reversing the order can change these pairs while leaving unigram counts unchanged. A palindrome is a counterexample to an unconditional change.

## 4. Why preserve raw text?

It lets you trace a prediction back to what normalization retained or discarded.

### Is lowercasing always appropriate?

Case can distinguish names, abbreviations and ordinary words. Check task-specific minimal pairs.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum frequency | vocabulary cutoff | large sparse space | rare entities erased |

**Strength.** Can consolidate spelling variants.

**Assumptions and limitations.** Normalization may remove identity, case or negation cues.

**Time and space.** Expected counting takes $O(T)$ with a hash map. Sparse storage scales with nonzero counts plus V.

| Method or check | How to use it |
|---|---|
| **Decode** | Verify character encoding. |
| **Normalize Unicode** | Choose canonical forms carefully. |
| **Remove markup** | Keep meaningful boundaries. |
| **Resolve whitespace** | Avoid joining unrelated words. |
| **Handle case** | Preserve informative capitalization. |
| **Handle punctuation** | Protect codes and decimals. |
| **Handle numbers** | Decide whether magnitudes matter. |
| **Tokenize** | Define word or subword boundaries. |
| **Handle contractions** | Keep negation visible. |
| **Review stopwords** | Test removals on task examples. |
| **Lemmatize or stem** | Merge forms only if useful. |
| **Index and mask** | Fit vocabulary on training rows and mark padding. |

## 6. Experiment

Fit unigram and bigram vocabularies on training strings and compare reversed phrases and unknown terms.

<details>
<summary>Worked solution</summary>

The reversed pair should have identical unigram counts and different bigram counts.

</details>

## 7. Problem set

1. Why preserve raw text?
2. Is lowercasing always appropriate?
3. Fit unigram and bigram vocabularies on training strings and compare reversed phrases and unknown terms.

[Open the problem set](../notebooks/11_text_preprocessing.ipynb) · [Categorical Encoding](../notes/09_encoding.md) · [Text Features and TF–IDF](../notes/19_text_features.md)

Further reading · [Text](https://scikit-learn.org/stable/modules/feature_extraction.html) · [Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

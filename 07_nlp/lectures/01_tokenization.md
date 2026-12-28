# 07.1a · Tokenization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_tokenization.md) · [Lecture](../lectures/01_tokenization.md) · [Notebook](../notebooks/01_tokenization.ipynb)

**Syllabus coverage.** Tokenization (Char, Word, BPE, WordPiece, SentencePiece)

## 1. How can a model read a word it has never seen?

A tokenizer cuts text into units with vocabulary IDs. A whole-word vocabulary may lose “replaying” to an unknown token. Pieces such as “re”, “play” and “ing” reuse familiar units.

![raw sentence → split or merge → piece IDs → embedding rows](../diagrams/01_tokenization.svg)

Start with boundary markers. Learn a vocabulary from the training corpus, freeze it and apply the same segmentation rule to new sentences. Convert piece IDs to rows before any contextual processing.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $s,t$ | string and one segmentation |
| $V$ | vocabulary size |
| $T$ | number of pieces |
| $X$ | T by V indicator matrix |
| $E$ | V by d embedding table |
| $p(u)$ | probability of piece u |
| $\mathcal V$ | set of vocabulary pieces |
| $H$ | T by d output vectors |
| $i,j$ | piece boundary offsets in the recurrence |
| $F$ | minimum cumulative negative log probability |

$$
X_{ij}=\mathbf1[t_i=j],\qquad H=XE\tag{1}
$$

Each row selects a vector. To choose pieces, a unigram tokenizer treats their probabilities as independent before conditioning on the string. Products become sums under a logarithm. Let $F(j)$ be the minimum cost for the first $j$ characters, starting with $F(0)=0$.

$$
F(j)=\min_{i<j:\,s_{i:j}\in\mathcal V}\{F(i)-\log p(s_{i:j})\}\tag{2}
$$

Here $\mathcal V$ is the piece set and the slice excludes endpoint $j$. Every segmentation ending at $j$ has a final nonempty piece $s_{i:j}$. Replacing its prefix by a cheaper one leaves that last piece unchanged, so the best cost for this choice is $F(i)-\log p(s_{i:j})$. Use positive piece masses, set unreachable costs to $+\infty$, and backtrack only from a finite final cost. Characters give long sequences. Words give many rare types. BPE repeatedly merges frequent adjacent pairs. WordPiece typically decodes by longest valid prefix with continuation markers. SentencePiece can train BPE or unigram models directly on raw text.

## 3. A worked example

Use **Piece IDs** as the left matrix and **Embedding table** as the right. Predict the shape of **Token vectors** and compute the top-left entry.

![Piece IDs times Embedding table gives Token vectors](../diagrams/matrix/01_tokenization.svg)

$$
\begin{bmatrix}1&0&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&1\\1&3\\0&4\end{bmatrix}=\begin{bmatrix}2&1\\0&4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(1) + (0)(0)=2$. Selecting IDs one and three skips row two. Repeated IDs would repeat the corresponding vector.

## 4. Can the longest valid piece lose?

For “ab”, compare $p(ab)=0.05$ with $p(a)p(b)=0.4(0.3)=0.12$. The two-piece path wins despite using more tokens.

### How does a BPE merge change length?

The pair “a b” appears twice without overlap in “a b a b c”. Replacing each occurrence by one symbol changes length from five to three. If $m$ disjoint pairs merge in a length-$T$ input, the new length is $T-m$. Overlapping pairs cannot both consume the middle symbol.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Vocabulary size | granularity | long inputs | rare embeddings |

**Strength.** Subwords share evidence across forms.

**Assumptions and limitations.** Fit merges on training text. Check byte or unknown fallback for missing characters.

**Time and space.** Lookup takes $O(Td)$ time with $O(Vd)$ table space. Trying all spans up to length $m$ costs $O(m\lvert s\rvert)$ with constant-time scores.

## 6. Experiment

Implement a minimum-cost segmentation for “ab” and vary the mass on the whole word.

<details>
<summary>Interpret the diagnostic</summary>

A change near 0.12 marks a switch between the two paths. Unused probability can belong to other pieces.

</details>

## 7. Problem set

1. Can the longest valid piece lose?
2. Use **Piece IDs** as the left matrix and **Embedding table** as the right. Predict the shape of **Token vectors** and compute the top-left entry.
3. Implement a minimum-cost segmentation for “ab” and vary the mass on the whole word.

[Open the problem set](../notebooks/01_tokenization.ipynb) · [One-Hot Encoding](../notes/09_one_hot.md) · [FastText](../notes/16_fasttext.md)

Further reading · [SentencePiece](https://arxiv.org/abs/1808.06226)

# 07.2h · FastText

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/16_fasttext.md) · [Lecture](../lectures/16_fasttext.md) · [Notebook](../notebooks/16_fasttext.ipynb)

**Syllabus coverage.** FastText

## 1. Can a word absent from training still have a vector?

FastText represents a word using character n-grams. Related spellings can share features such as “ing”. A new word can use trained subwords even when its full-word entry is missing.

![mark boundaries → extract character grams → gather vectors → sum and predict](../diagrams/16_fasttext.svg)

Mark word boundaries, extract overlapping character sequences and gather their trained rows. Sum the rows, then use the resulting word vector in a context prediction objective.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $M$ | V by G subword counts |
| $Z$ | G by d subword vectors |
| $H$ | V word representations |
| $u$ | context vector |
| $y$ | binary pair label |
| $s_i$ | scalar compatibility with context u |
| $\sigma$ | logistic sigmoid |

$$
H=MZ,\qquad s_i=H_{i:}u\tag{1}
$$

Include a dedicated full-word feature for known words. In a sampled logistic objective the pair loss is $\log(1+e^{s_i})-ys_i$. Its derivative is the prediction error. The transpose sends shared errors to every participating n-gram.

$$
\nabla_Z L=M^\top\nabla_H L,\qquad \nabla_{H_{i:}}L=(\sigma(s_i)-y)u^\top\tag{2}
$$

Here $\sigma$ is the sigmoid. Under summation, aligned vectors increase the norm while opposing vectors can cancel. For $m$ independent centered vectors with common expected squared norm $s^2$, the expected squared norm of their sum is $ms^2$ because the expected cross terms vanish. Some implementations average the components. Hash buckets reduce storage but can mix unrelated strings.

## 3. A worked example

Use **Subword counts** as the left matrix and **Gram vectors** as the right. Predict the shape of **Word vectors** and compute the top-left entry.

![Subword counts times Gram vectors gives Word vectors](../diagrams/matrix/16_fasttext.svg)

$$
\begin{bmatrix}1&1&0\\0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\1&1\\0&1\end{bmatrix}=\begin{bmatrix}2&1\\1&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1) + (0)(0)=2$. Both words include the middle feature. Their vectors $(2,1)$ and $(1,2)$ have cosine $4/5$.

## 4. How does a new word inherit an update?

If one shared vector moves by $\delta$, every sum containing it once moves by the same $\delta$. A word using none of its trained grams gains nothing.

### How many length-three grams does “cat” have?

Adding one marker at each end gives five symbols. Sliding a width-three window produces $5-3+1=3$ grams. In general a padded string of length $m$ contributes $\max(0,m-k+1)$ occurrences of length $k$.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum gram length | shared fragments | accidental overlap | few usable grams |

**Strength.** Rare inflections borrow information.

**Assumptions and limitations.** Similar spelling does not guarantee similar meaning. Evaluate unseen words separately.

**Time and space.** Summing $m$ grams costs $O(md)$ per word and $O(Gd)$ table space.

## 6. Experiment

Build character n-gram sets only from training words. Measure coverage for an unseen inflection and an unrelated word.

<details>
<summary>Interpret the diagnostic</summary>

Longer fragments reduce reuse. Report when the unseen word has no recognized grams.

</details>

## 7. Problem set

1. How does a new word inherit an update?
2. Use **Subword counts** as the left matrix and **Gram vectors** as the right. Predict the shape of **Word vectors** and compute the top-left entry.
3. Build character n-gram sets only from training words. Measure coverage for an unseen inflection and an unrelated word.

[Open the problem set](../notebooks/16_fasttext.ipynb) · [Tokenization](../notes/01_tokenization.md) · [Word2Vec](../notes/14_word2vec.md)

Further reading · [Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606)

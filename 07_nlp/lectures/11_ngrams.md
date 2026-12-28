# 07.2c · N-grams

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/11_ngrams.md) · [Lecture](../lectures/11_ngrams.md) · [Notebook](../notebooks/11_ngrams.ipynb)

**Syllabus coverage.** N-grams

## 1. How much context is needed to predict the next word?

An n-gram model remembers the preceding n minus one tokens. A bigram can learn that “New” often precedes “York”, even when “York” is uncommon overall.

![token sequence → history counts → smooth rows → next-token probabilities](../diagrams/11_ngrams.svg)

Extract histories with a sliding window. Count the token that follows each history, add smoothing and normalize each history separately before scoring a new sentence.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $C$ | H histories by V continuation counts |
| $N_h$ | total count after history h |
| $\alpha$ | additive smoothing |
| $P$ | conditional probabilities |
| $T$ | token count |
| $h,j$ | history row and continuation column |

$$
P_{hj}=\frac{C_{hj}+\alpha}{N_h+V\alpha},\qquad N_h=\sum_j C_{hj}\tag{1}
$$

For unsmoothed maximum likelihood maximize $\sum_j C_{hj}\log P_{hj}$ subject to row sum one. For $N_h>0$ an optimizer assigns no mass to zero counts, since moving such mass to an observed outcome strictly increases the objective. On the positive-count support, $C_{hj}/P_{hj}=\lambda$ gives $P_{hj}=C_{hj}/\lambda$, hence $\lambda=N_h$ by summation. Concavity ensures optimality. For an unseen history the likelihood is constant and unsmoothed normalization is undefined. Adding $\alpha>0$ to every count before normalization gives the displayed estimate.

$$
P=\operatorname{diag}((C+\alpha\mathbf1\mathbf1^\top)\mathbf1)^{-1}(C+\alpha\mathbf1\mathbf1^\top)\tag{2}
$$

Multiply conditional probabilities along the sequence or add their logarithms. Mark sentence starts and ends explicitly so that unrelated sentences do not create transitions.

## 3. A worked example

Use **History selectors** as the left matrix and **Bigram table** as the right. Predict the shape of **Next distributions** and compute the top-left entry.

![History selectors times Bigram table gives Next distributions](../diagrams/matrix/11_ngrams.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5&1/5\\3/10&7/10\end{bmatrix}=\begin{bmatrix}4/5&1/5\\3/10&7/10\\4/5&1/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(4/5) + (0)(3/10)=4/5$. The same history always gives the same distribution even when earlier words differ.

## 4. What does an unseen history predict?

If all counts vanish and $\alpha>0$, every probability is $\alpha/(V\alpha)=1/V$. Backoff can use lower-order statistics instead.

### Does smoothing favor rare or common outcomes?

For counts $(9,1)$, adding one changes probabilities from $(0.9,0.1)$ to $(10/12,2/12)$. In general the smoothed row mixes the empirical distribution and uniform distribution with empirical weight $N_h/(N_h+V\alpha)$.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Order n | context length | lost phrases | many unseen histories |

**Strength.** Counts give a transparent baseline.

**Assumptions and limitations.** Unsmoothed zero probabilities make test log loss infinite. Use held-out smoothing.

**Time and space.** For fixed order training takes $O(T)$ count updates and space proportional to distinct n-grams.

## 6. Experiment

Smooth an observed and an unseen bigram row. Track the most frequent continuation as smoothing increases.

<details>
<summary>Interpret the diagnostic</summary>

The observed row moves toward uniform while the unseen row stays there.

</details>

## 7. Problem set

1. What does an unseen history predict?
2. Use **History selectors** as the left matrix and **Bigram table** as the right. Predict the shape of **Next distributions** and compute the top-left entry.
3. Smooth an observed and an unseen bigram row. Track the most frequent continuation as smoothing increases.

[Open the problem set](../notebooks/11_ngrams.ipynb) · [TF-IDF](../notes/12_tfidf.md) · [Causal Language Modeling](../notes/20_causal_lm.md)

Further reading · [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)

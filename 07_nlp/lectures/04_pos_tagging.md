# 07.1d · Part-of-Speech Tagging

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_pos_tagging.md) · [Lecture](../lectures/04_pos_tagging.md) · [Notebook](../notebooks/04_pos_tagging.ipynb)

**Syllabus coverage.** POS Tagging

## 1. Why does “book” change its tag in “book flights” and “a book”?

A tagger assigns each token a grammatical role. In a hidden Markov model, tag transitions encode which roles follow each other and emission probabilities encode which words each role can produce.

![tokens → emission scores → Viterbi table → best tag path](../diagrams/04_pos_tagging.svg)

Estimate transition and emission rows from tagged training text. At each token combine the incoming path scores with its emission score and save the winning predecessor for each tag.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $x_t,y_t$ | observed word and hidden tag |
| $A$ | K by K tag transition probabilities |
| $B$ | K by V word emission probabilities |
| $\pi$ | initial tag distribution |
| $D_t$ | one best log score per possible ending tag at position t |
| $T,K,V$ | word count, tag count and vocabulary size |
| $i,j$ | previous and current tag indices |

$$
p(x,y)=\pi_{y_1}B_{y_1x_1}\prod_{t=2}^T A_{y_{t-1}y_t}B_{y_tx_t}\tag{1}
$$

Initialize $D_1(j)=\log\pi_j+\log B_{jx_1}$. Every path ending at tag $j$ must arrive from some $i$. For each arrival retain the best prefix, since its future score depends only on the current tag.

$$
D_t(j)=\log B_{jx_t}+\max_i[D_{t-1}(i)+\log A_{ij}]\tag{2}
$$

Record the maximizing predecessor and backtrack from the best final tag. Estimate each probability row from normalized training counts with smoothing. Replacing max by summation in probability space gives the forward probability calculation.

## 3. A worked example

Use **Tag belief** as the left matrix and **Transition** as the right. Predict the shape of **Next prior** and compute the top-left entry.

![Tag belief times Transition gives Next prior](../diagrams/matrix/04_pos_tagging.svg)

$$
\begin{bmatrix}4/5&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/10&9/10\\3/5&2/5\end{bmatrix}=\begin{bmatrix}1/5&4/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1/10) + (1/5)(3/5)=1/5$. The second tag has prior 0.8 before seeing the next word. This multiplication sums possible paths. In the two-position experiment the belief is the starting distribution conditional on the first word, so the total is evidence for the second word given the first. Viterbi keeps only the largest contribution to each column.

## 4. Does the best final tag determine the best first tag?

Only with the predecessor table. Two prefixes can reach the same final tag. Its score stores a maximum and discards the identity of the maximizing prefix unless recorded.

### Can the next word overturn a strong prior?

Multiply the worked prior $(0.2,0.8)$ by likelihoods $(0.9,0.1)$ elementwise. The unnormalized posterior is $(0.18,0.08)$. After division by 0.26, tag one has probability $9/13$ and becomes the more likely tag.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Smoothing | unseen events | impossible paths | nearly uniform scores |

**Strength.** Viterbi finds a global optimum under the model.

**Assumptions and limitations.** First-order transitions ignore distant context. Reserve probability for unseen words.

**Time and space.** Decoding costs $O(TK^2)$ time and $O(TK)$ backpointers for $K$ tags.

## 6. Experiment

Compute the final best-path probability and the total evidence as the second word becomes more likely under tag two.

<details>
<summary>Interpret the diagnostic</summary>

The sum over paths must dominate the largest individual path.

</details>

## 7. Problem set

1. Does the best final tag determine the best first tag?
2. Use **Tag belief** as the left matrix and **Transition** as the right. Predict the shape of **Next prior** and compute the top-left entry.
3. Compute the final best-path probability and the total evidence as the second word becomes more likely under tag two.

[Open the problem set](../notebooks/04_pos_tagging.ipynb) · [Named Entity Recognition](../notes/05_ner.md) · [Dependency Parsing](../notes/07_dependency_parsing.md)

Further reading · [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)

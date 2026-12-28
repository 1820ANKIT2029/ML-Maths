# 07.1e · Named Entity Recognition

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_ner.md) · [Lecture](../lectures/05_ner.md) · [Notebook](../notebooks/05_ner.ipynb)

**Syllabus coverage.** NER

## 1. How can the right token labels still yield the wrong entity?

NER locates spans such as “New York” and labels their type. BIO marks the beginning, inside and outside positions. A linear-chain conditional random field scores the entire sequence.

![context rows → BIO logits → transition constraints → typed spans](../diagrams/05_ner.svg)

Mark word boundaries and allowed tag transitions first. Compute per-token scores, then compare entire legal paths. Turn the winning BIO labels into spans before evaluating them.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | T by d contextual features |
| $W$ | d by K tag weights |
| $E$ | T by K emission scores |
| $A$ | K by K transition scores |
| $y$ | gold path |
| $z$ | candidate path |
| $T,d,K$ | token count, hidden width and tag count |
| $L$ | negative log probability of the annotated path |

$$
E=HW,\qquad s(z)=\sum_t E_{t,z_t}+\sum_{t>1}A_{z_{t-1},z_t}\tag{1}
$$

Set invalid transitions and invalid starting labels to negative infinity. Exponentiating valid scores and dividing by their sum defines a conditional distribution. Taking the negative log of the gold probability gives

$$
L=\log\sum_{z\ {\rm valid}} e^{s(z)}-s(y),\quad \frac{\partial L}{\partial E_{tj}}=p(z_t=j\mid H)-\mathbf1[y_t=j]\tag{2}
$$

Differentiating the log sum retains only paths containing label $j$ at $t$. Let $F_t(j)$ be the log total weight of legal prefixes ending in $j$. Set $F_1(j)=E_{1j}$ for legal starts and $-\infty$ otherwise. Grouping paths by the previous tag gives $F_t(j)=E_{tj}+\log\sum_i\exp(F_{t-1}(i)+A_{ij})$. The first term of $L$ is $\log\sum_j\exp F_T(j)$. Require a legal gold path, which also ensures a nonempty normalizer. During prediction use a maximum and backtrack. Score exact typed spans.

## 3. A worked example

Use **Token features** as the left matrix and **BIO weights** as the right. Predict the shape of **Emission scores** and compute the top-left entry.

![Token features times BIO weights gives Emission scores](../diagrams/matrix/05_ner.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&3&0\\0&4&1\end{bmatrix}=\begin{bmatrix}2&3&0\\0&4&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(0)=2$. Columns are B, I, O for one entity type. Independent maxima give I,I. The first I is illegal, so with zero scores on valid transitions B,I wins.

## 4. What happens if one end of a two-token name is missed?

Under exact span scoring the short prediction contributes one false positive and the missed full name contributes one false negative. Token accuracy may still look high.

### How many valid two-token paths exist with one entity type?

A first B allows B, I or O. A first O permits only B or O. Hence $3+2=5$ of nine paths are legal. With all logits zero and valid transitions free, each valid path has probability $1/5$.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Transition strength | sequence preference | fragmented predictions | context ignored |

**Strength.** Structured decoding enforces valid spans.

**Assumptions and limitations.** Misaligned subwords can shift an entire boundary. Map predictions back to source offsets.

**Time and space.** Dense decoding costs $O(TK^2)$ time and $O(TK)$ path storage.

## 6. Experiment

Enumerate two-token paths and compare the probability of B,I before and after enforcing BIO constraints.

<details>
<summary>Interpret the diagnostic</summary>

A constrained normalizer excludes impossible paths. The legal scores themselves should stay fixed.

</details>

## 7. Problem set

1. What happens if one end of a two-token name is missed?
2. Use **Token features** as the left matrix and **BIO weights** as the right. Predict the shape of **Emission scores** and compute the top-left entry.
3. Enumerate two-token paths and compare the probability of B,I before and after enforcing BIO constraints.

[Open the problem set](../notebooks/05_ner.ipynb) · [Part-of-Speech Tagging](../notes/04_pos_tagging.md) · [Information Extraction](../notes/49_information_extraction.md)

Further reading · [Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360)

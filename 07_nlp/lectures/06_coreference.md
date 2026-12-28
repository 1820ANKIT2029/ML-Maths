# 07.1f · Coreference Resolution

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_coreference.md) · [Lecture](../lectures/06_coreference.md) · [Notebook](../notebooks/06_coreference.ipynb)

**Syllabus coverage.** Coreference Resolution

## 1. Who does “she” refer to after two people are introduced?

Coreference links expressions that denote the same entity. An antecedent model lets each mention point to an earlier span or a dummy choice that starts a new cluster.

![candidate spans → pair similarities → earlier mentions only → link clusters](../diagrams/06_coreference.svg)

Identify possible mentions and score each against earlier mentions. Compare the best link with starting a new group. Merge linked mentions, then evaluate the resulting clusters.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d mention vectors |
| $W$ | d by d compatibility matrix |
| $S$ | n by n scores |
| $A_i$ | earlier candidates plus dummy |
| $G_i$ | valid gold choices |
| $n,d$ | candidate mention count and representation width |
| $L_i$ | negative log probability of any acceptable antecedent |

$$
S=HWH^\top,\qquad p_i(j)=\frac{\exp S_{ij}}{\sum_{k\in A_i}\exp S_{ik}}\tag{1}
$$

The matrix product supplies scores for actual mentions. Append a separate dummy score $S_{i,\varnothing}$, take $p_i(j)$ only for $j\in A_i$, and require $\varnothing\ne G_i\subseteq A_i$ for the loss to be finite. If several earlier mentions refer to the same person, credit all of them. Add their probabilities before taking the logarithm.

$$
L_i=\log\sum_{k\in A_i}e^{S_{ik}}-\log\sum_{j\in G_i}e^{S_{ij}}\tag{2}
$$

The difference follows by canceling the common denominator. If the mention begins a cluster, include the dummy as the gold choice. Linking each selected pair and taking connected components produces clusters.

## 3. A worked example

Use **Mention rows** as the left matrix and **Earlier keys** as the right. Predict the shape of **Candidate scores** and compute the top-left entry.

![Mention rows times Earlier keys gives Candidate scores](../diagrams/matrix/06_coreference.svg)

$$
\begin{bmatrix}1&0\\0&1\\4/5&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}1&0\\0&1\\4/5&1/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. With identity compatibility the third mention scores 0.8 against the first and 0.2 against the second. The first two rows still need a chronological mask.

## 4. Why does giving credit to either of two mentions help?

With candidate probabilities 0.4, 0.5 and 0.1, accepting the first two gives loss $-\log0.9$ instead of $-\log0.4$. The first objective rewards their total mass.

### Can one mistaken link affect several pairs?

Joining clusters of sizes three and four implies $3\cdot4=12$ new cross-cluster pairs. If the clusters refer to different entities, all twelve become false positives even though the original error was a single link.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Antecedent cap | eligible history | distant links lost | expensive comparisons |

**Strength.** Marginalization permits multiple valid links.

**Assumptions and limitations.** A missing gold span cannot be recovered by the linker. Measure candidate recall separately.

**Time and space.** Given projected rows, all pairs take $O(n^2d)$ work and $O(n^2)$ scores.

## 6. Experiment

Raise the dummy score and compare gold cluster probability to the probability of a single accepted antecedent.

<details>
<summary>Interpret the diagnostic</summary>

The new-cluster probability increases while both previous links lose probability.

</details>

## 7. Problem set

1. Why does giving credit to either of two mentions help?
2. Use **Mention rows** as the left matrix and **Earlier keys** as the right. Predict the shape of **Candidate scores** and compute the top-left entry.
3. Raise the dummy score and compare gold cluster probability to the probability of a single accepted antecedent.

[Open the problem set](../notebooks/06_coreference.ipynb) · [Named Entity Recognition](../notes/05_ner.md) · [Information Extraction](../notes/49_information_extraction.md)

Further reading · [End-to-end Neural Coreference Resolution](https://arxiv.org/abs/1707.07045)

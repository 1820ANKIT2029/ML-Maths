# 07.5e · Information Extraction

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/49_information_extraction.md) · [Lecture](../lectures/49_information_extraction.md) · [Notebook](../notebooks/49_information_extraction.ipynb)

**Syllabus coverage.** Information Extraction (RE, EE, NER)

## 1. How can a sentence become a record of who did what to whom?

Named entity recognition finds spans. Relation extraction (RE) links pairs such as person and employer. Event extraction (EE) adds an event trigger and argument roles such as buyer, seller and price.

![mark spans → encode entities → score directed pairs → assign event roles](../diagrams/49_information_extraction.svg)

Extract entities with source offsets, create ordered candidate pairs and determine the relation between each pair. For events, link each participant to the relevant trigger and role.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d span rows |
| $W_r$ | d by d relation map |
| $S_r$ | pair logits |
| $P_r$ | probabilities |
| $Y_r$ | binary relation targets |
| $r$ | relation type index |
| $E_r$ | n by n pairwise logit errors |
| $L$ | sum of supervised binary losses |

$$
S_r=HW_rH^\top,\qquad P_r=\sigma(S_r)\tag{1}
$$

For ordered pair $(i,j)$ the logit is $h_i^\top W_r h_j$. A nonsymmetric map can distinguish the two directions. With summed binary cross entropy define errors $E_r=P_r-Y_r$ and zero any masked entries.

$$
\nabla_{W_r}L=H^\top E_rH\tag{2}
$$

The derivative of a pair score is the outer product $h_i h_j^\top$. Summing these products gives the matrix expression. For events replace the left span rows by trigger rows and learn a map per role.

## 3. A worked example

Use **Transformed spans** as the left matrix and **Span transpose** as the right. Predict the shape of **Directed scores** and compute the top-left entry.

![Transformed spans times Span transpose gives Directed scores](../diagrams/matrix/49_information_extraction.svg)

$$
\begin{bmatrix}0&3\\-1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}0&3\\-1&0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (3)(0)=0$. The first entity points to the second with score three. The reverse relation has score −1. Enforcing symmetry would erase that distinction.

## 4. Which relations require symmetry?

A symmetric relation such as sibling-of can use $(W+W^\top)/2$. An employment direction generally cannot use this restriction.

### How can entity errors limit relation recall?

If each endpoint is detected independently with probability 0.9 and the linker succeeds with probability 0.8 given both, expected relation recall is $0.9^2(0.8)=0.648$. Gold-span evaluation isolates the final factor.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Candidate threshold | pairs kept | many false links | lost arguments |

**Strength.** Structured records support explicit role checks.

**Assumptions and limitations.** Early entity misses cascade. Evaluate both gold-span and predicted-span results.

**Time and space.** With projected spans, one relation costs $O(n^2d)$ work and $O(n^2)$ scores.

## 6. Experiment

Interpolate between a directed and a symmetric scorer. Track the two opposite edge probabilities.

<details>
<summary>Interpret the diagnostic</summary>

Equal scores at the symmetric endpoint should erase direction.

</details>

## 7. Problem set

1. Which relations require symmetry?
2. Use **Transformed spans** as the left matrix and **Span transpose** as the right. Predict the shape of **Directed scores** and compute the top-left entry.
3. Interpolate between a directed and a symmetric scorer. Track the two opposite edge probabilities.

[Open the problem set](../notebooks/49_information_extraction.ipynb) · [Named Entity Recognition](../notes/05_ner.md) · [Dependency Parsing](../notes/07_dependency_parsing.md)

Further reading · [Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360) · [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)

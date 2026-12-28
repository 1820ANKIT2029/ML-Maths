# 13.1f · Zero-Shot Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_zero_shot.md) · [Lecture](../lectures/06_zero_shot.md) · [Notebook](../notebooks/06_zero_shot.ipynb)

### 1. The Big Picture (What & Why)

**How can a classifier choose a label it has never trained on?**

Zero-shot learning connects observations to information shared across labels, such as a description or attribute vector. An ordinary classifier with a fixed output per training class has no trained output for a new label.

**Real-world analogy.** You might identify an unfamiliar animal from a guide describing its stripes, size and habitat.

**Best used for.** Unseen classes with meaningful metadata and a learned or supplied mapping into the same space as the metadata.

### 2. How It Works (Intuition & Algorithm)

~~~text
Fit an input-to-attribute map on seen classes
      |
      v
Encode descriptions of unseen candidates
      |
      v
Rank their compatibility with each query
~~~

### 3. Visual / Diagram

![Zero-Shot Learning · No labeled examples from unseen classes enter training. Their descriptions supply information.](../diagrams/06_zero_shot.svg)

No labeled examples from unseen classes enter training. Their descriptions supply information.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d seen inputs |
| $Y$ | n by h target attributes from seen labels |
| $W$ | d by h feature-to-attribute map |
| $\lambda$ | positive ridge penalty |
| $Q$ | m by d query inputs |
| $A$ | c by h candidate descriptions |

$$
J(W)=\|XW-Y\|_F^2+\lambda\|W\|_F^2,\qquad \hat W=(X^\top X+\lambda I_d)^{-1}X^\top Y\tag{1}
$$

Here $I_d$ is the identity on input coordinates. Differentiate the squared error, add the penalty gradient and cancel the common factor two. The inverse requires $\lambda>0$ or full column rank when $\lambda=0$. This learns attributes shared across labels. Let N divide each nonzero row by its Euclidean norm.

$$
S=N(Q\hat W)N(A)^\top,\qquad \hat y_i=\arg\max_j S_{ij}\tag{2}
$$

Each entry is cosine similarity. No gradient update uses an unseen label. Define an abstention rule for zero vectors. Standard evaluation restricts candidates to unseen labels. Generalized evaluation includes seen labels as competitors.

#### Worked example

Multiply **Unit queries** by **Unit descriptions transposed**. Predict the shape of **Cosine scores** and work out its first entry.

![Unit queries times Unit descriptions transposed gives Cosine scores](../diagrams/matrix/06_zero_shot.svg)

$$
\begin{bmatrix}1&0\\0.6&0.8\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0&0.6\\0&1&0.8\end{bmatrix}=\begin{bmatrix}1&0&0.6\\0.6&0.8&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. The second query scores 0.6, 0.8 and one. Its best candidate is the third description even if that label was never seen during training.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Ridge penalty | attribute map complexity | fits noise | weak attribute predictions |
| Seen-class penalty | subtract from seen scores | bias toward familiar labels | suppresses valid seen predictions |

**Strengths**

- Can extend a label set without retraining.
- Descriptions make candidate similarities inspectable.

**Limitations**

- Transfer fails when descriptions omit distinguishing properties.
- Contamination of pretrained data can blur what counts as unseen.

**Time and space.** A dense solve uses $O(nd^2+d^3+ndh+d^2h)$ time and $O(d^2+dh)$ extra storage. A query uses $O(dh+ch)$ time with cached descriptions.

### 6. Practical Checks & Companion Notebook

**Experiment.** Train on four labeled directions. Test unseen directions with either correct or permuted semantic descriptions.

**Sanity check.** A class-disjoint split is essential. Inspect errors when seen categories are allowed to compete.

[Open the problem set](../notebooks/06_zero_shot.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does zero-shot mean no information about the new labels?**

<details>
<summary>Worked solution</summary>

No. A class name or description and prior representation learning supply the connection to the new task.

</details>

**Related topics.** [Few-Shot Learning](../notes/05_few_shot.md) · [One-Shot Learning](../notes/07_one_shot.md) · [Domain Adaptation](../notes/02_domain_adaptation.md)

Further reading · [Xian et al. · Zero-shot evaluation](https://arxiv.org/abs/1707.00600)

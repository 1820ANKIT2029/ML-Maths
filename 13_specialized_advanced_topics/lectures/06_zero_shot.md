# 13.1f · Zero-Shot Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_zero_shot.md) · [Lecture](../lectures/06_zero_shot.md) · [Notebook](../notebooks/06_zero_shot.ipynb)

## 1. How can a classifier choose a label it has never trained on?

Zero-shot learning connects observations to information shared across labels, such as a description or attribute vector. An ordinary classifier with a fixed output per training class has no trained output for a new label.

![Zero-Shot Learning · No labeled examples from unseen classes enter training. Their descriptions supply information.](../diagrams/06_zero_shot.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Unit queries** by **Unit descriptions transposed**. Predict the shape of **Cosine scores** and work out its first entry.

![Unit queries times Unit descriptions transposed gives Cosine scores](../diagrams/matrix/06_zero_shot.svg)

$$
\begin{bmatrix}1&0\\0.6&0.8\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0&0.6\\0&1&0.8\end{bmatrix}=\begin{bmatrix}1&0&0.6\\0.6&0.8&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. The second query scores 0.6, 0.8 and one. Its best candidate is the third description even if that label was never seen during training.

## 4. How can we expose bias toward seen classes?

Compute per-class average accuracy separately for seen and unseen sets, denoted s and u. For positive rates take the reciprocal of $(1/s+1/u)/2$, extending the result to zero when either rate vanishes.

$$
H=\frac{2su}{s+u}\tag{4}
$$

If both scores vanish set H to zero. A system that never recognizes unseen labels gets zero even when seen accuracy is perfect.

**Does zero-shot mean no information about the new labels?**

No. A class name or description and prior representation learning supply the connection to the new task.

## 5. Design choices and computational cost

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

## 6. Experiment

Train on four labeled directions. Test unseen directions with either correct or permuted semantic descriptions.

A class-disjoint split is essential. Inspect errors when seen categories are allowed to compete.

## 7. Problems for review

**1. Can identical descriptions be distinguished by this model?**

<details>
<summary>Worked solution</summary>

No. Their score columns coincide for every input, so any decision between them relies on tie-breaking.

</details>

**2. Increase query noise and compare unseen-only with generalized evaluation. Why can accuracy fall even when the same unseen candidates are present?**

<details>
<summary>Worked solution</summary>

Extra seen candidates can outrank the correct unseen class. The restricted test never counts those mistakes.

</details>

[Open the problem set](../notebooks/06_zero_shot.ipynb) · [Few-Shot Learning](../notes/05_few_shot.md) · [One-Shot Learning](../notes/07_one_shot.md) · [Domain Adaptation](../notes/02_domain_adaptation.md)

Further reading · [Xian et al. · Zero-shot evaluation](https://arxiv.org/abs/1707.00600)

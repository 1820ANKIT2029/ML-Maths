# 13.1e · Few-Shot Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_few_shot.md) · [Lecture](../lectures/05_few_shot.md) · [Notebook](../notebooks/05_few_shot.ipynb)

## 1. How do we recognize a new class from five examples?

Few-shot learning restricts the labels available for each new class. A useful embedding lets a small labeled set describe a class without fitting a high-dimensional decision boundary from scratch.

![Few-Shot Learning · Ways count candidate classes. Shots count labeled examples per class.](../diagrams/05_few_shot.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $N,K$ | class count and shots per class |
| $Z$ | NK by h support embeddings |
| $G$ | NK by N one-hot class indicators |
| $P$ | N by h matrix of prototypes |
| $Q$ | m by h query embeddings |
| $D$ | m by N squared distance matrix |

$$
P=\frac{G^\top Z}{K},\qquad D_{ij}=\|Q_i\|^2+\|P_j\|^2-2(QP^\top)_{ij}\tag{1}
$$

The class average minimizes total squared distance to support points. Differentiate with respect to a proposed center and set the sum of displacements to zero. Expanding the query distance yields a matrix product shared by all comparisons. Divide by individual counts if the classes are unbalanced.

$$
\hat y_i=\arg\min_j D_{ij},\qquad L=-\frac1m\sum_i\log\frac{\exp(-D_{i,y_i}/T)}{\sum_j\exp(-D_{ij}/T)}\tag{2}
$$

A positive temperature T controls confidence. During episodic training, minimize this loss on training-task queries through a learned encoder. At evaluation freeze the encoder and compute prototypes only from the new support set.

## 3. A worked example

Multiply **Class averaging** by **Support embeddings**. Predict the shape of **Prototypes** and work out its first entry.

![Class averaging times Support embeddings gives Prototypes](../diagrams/matrix/05_few_shot.svg)

$$
\begin{bmatrix}0.5&0.5&0&0\\0&0&0.5&0.5\end{bmatrix}\quad\times\quad\begin{bmatrix}0&0\\2&0\\3&2\\5&2\end{bmatrix}=\begin{bmatrix}1&0\\4&2\end{bmatrix}\tag{3}
$$

The first entry is $(0.5)(0) + (0.5)(2) + (0)(3) + (0)(5)=1$. This smaller two-shot example gives centers (1,0) and (4,2). Query (2,0) has squared distances one and eight, so class one wins.

## 4. How quickly should prototype uncertainty decrease?

For K independent support vectors from one class with mean mu and covariance Sigma, cross-covariances vanish. The variance of their average follows by summing the variances.

$$
\operatorname{Cov}(P_j)=\Sigma/K,\qquad \mathbb E\|P_j-\mu\|^2=\operatorname{tr}(\Sigma)/K\tag{4}
$$

Averaging four independent shots halves root mean squared center error. Four crops of the same image may provide much less benefit.

**Are five shots five labels total?**

Only in a one-class problem. A five-way five-shot support set has 25 labeled examples.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Shots K | support evidence | unstable estimates | higher labeling cost |
| Temperature | probability sharpness | overconfident scores | nearly uniform probabilities |

**Strengths**

- No target optimization is required for nearest means.
- Works with a variable number of classes.

**Limitations**

- A single mean can hide multiple clusters.
- Results vary with the sampled support set.

**Time and space.** With class indexing, averaging costs $O(NKh)$ time and $O(Nh)$ storage. Each query needs $O(Nh)$ work.

## 6. Experiment

Estimate accuracy across independent synthetic tasks while increasing support size.

Use identical classes and queries for the different shot counts in each task. Plot uncertainty across tasks.

## 7. Problems for review

**1. Why report intervals over tasks rather than individual queries?**

<details>
<summary>Worked solution</summary>

Queries share prototypes within an episode. Independent episodes capture variability from the choice of support set.

</details>

**2. Duplicate each one-shot support vector eight times. Does this reproduce eight independent shots?**

<details>
<summary>Worked solution</summary>

No. The centroid stays unchanged because all copies share the same error.

</details>

[Open the problem set](../notebooks/05_few_shot.ipynb) · [Meta-Learning · MAML and Prototypical Networks](../notes/04_meta_learning.md) · [Zero-Shot Learning](../notes/06_zero_shot.md) · [One-Shot Learning](../notes/07_one_shot.md)

Further reading · [Snell et al. · Prototypical networks](https://arxiv.org/abs/1703.05175)

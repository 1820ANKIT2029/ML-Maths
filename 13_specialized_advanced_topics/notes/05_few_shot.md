# 13.1e · Few-Shot Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_few_shot.md) · [Lecture](../lectures/05_few_shot.md) · [Notebook](../notebooks/05_few_shot.ipynb)

### 1. The Big Picture (What & Why)

**How do we recognize a new class from five examples?**

Few-shot learning restricts the labels available for each new class. A useful embedding lets a small labeled set describe a class without fitting a high-dimensional decision boundary from scratch.

**Real-world analogy.** A few examples of each bird call help you identify which group a new sound resembles.

**Best used for.** Novel categories with a handful of representative labels, a transferable encoder and independent evaluation episodes.

### 2. How It Works (Intuition & Algorithm)

~~~text
Draw N classes with K labeled support examples each
      |
      v
Average support vectors within each class
      |
      v
Predict independent queries by nearest centroid
~~~

### 3. Visual / Diagram

![Few-Shot Learning · Ways count candidate classes. Shots count labeled examples per class.](../diagrams/05_few_shot.svg)

Ways count candidate classes. Shots count labeled examples per class.

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Multiply **Class averaging** by **Support embeddings**. Predict the shape of **Prototypes** and work out its first entry.

![Class averaging times Support embeddings gives Prototypes](../diagrams/matrix/05_few_shot.svg)

$$
\begin{bmatrix}0.5&0.5&0&0\\0&0&0.5&0.5\end{bmatrix}\quad\times\quad\begin{bmatrix}0&0\\2&0\\3&2\\5&2\end{bmatrix}=\begin{bmatrix}1&0\\4&2\end{bmatrix}\tag{3}
$$

The first entry is $(0.5)(0) + (0.5)(2) + (0)(3) + (0)(5)=1$. This smaller two-shot example gives centers (1,0) and (4,2). Query (2,0) has squared distances one and eight, so class one wins.

### 5. Key Hyperparameters & Trade-offs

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

### 6. Practical Checks & Companion Notebook

**Experiment.** Estimate accuracy across independent synthetic tasks while increasing support size.

**Sanity check.** Use identical classes and queries for the different shot counts in each task. Plot uncertainty across tasks.

[Open the problem set](../notebooks/05_few_shot.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Are five shots five labels total?**

<details>
<summary>Worked solution</summary>

Only in a one-class problem. A five-way five-shot support set has 25 labeled examples.

</details>

**Related topics.** [Meta-Learning · MAML and Prototypical Networks](../notes/04_meta_learning.md) · [Zero-Shot Learning](../notes/06_zero_shot.md) · [One-Shot Learning](../notes/07_one_shot.md)

Further reading · [Snell et al. · Prototypical networks](https://arxiv.org/abs/1703.05175)

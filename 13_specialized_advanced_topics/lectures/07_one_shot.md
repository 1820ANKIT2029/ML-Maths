# 13.1g · One-Shot Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_one_shot.md) · [Lecture](../lectures/07_one_shot.md) · [Notebook](../notebooks/07_one_shot.ipynb)

## 1. How can one example stand in for an entire class?

One-shot learning provides one labeled reference per new class. A similarity rule learned across earlier classes can compare a query with each reference, avoiding a separate parameter fit from a single example.

![One-Shot Learning · A prototype with one shot is simply the support embedding. A bad reference affects every query.](../diagrams/07_one_shot.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $S$ | c by h unit reference vectors |
| $Q$ | m by h unit query vectors |
| $Y$ | c by c one-hot reference labels |
| $T$ | positive temperature |
| $P$ | m by c class probabilities |

$$
L=QS^\top/T,\qquad P=\operatorname{softmax}_{\rm row}(L)Y,\quad \hat y_i=\arg\max_j P_{ij}\tag{1}
$$

The matrix L contains scaled similarities. Row softmax exponentiates entries and divides by their row sum. With one reference per class, the largest similarity wins. Unit normalization links Euclidean and cosine matching.

$$
\|q-s\|^2=2-2q^\top s,\qquad \frac{\partial(-\log P_{i,y_i})}{\partial L_{ij}}=\operatorname{softmax}(L_i)_j-\mathbf1[j=j_i^*]\tag{2}
$$

Here q and s are normalized rows and $j_i^*$ indexes the correct reference. During training on separate classes, propagate the gradient through both branches of the shared encoder. At evaluation no new weight update is required.

## 3. A worked example

Multiply **Queries** by **Gallery transposed**. Predict the shape of **Similarities** and work out its first entry.

![Queries times Gallery transposed gives Similarities](../diagrams/matrix/07_one_shot.svg)

$$
\begin{bmatrix}0.8&0.6\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}0.8&0.6\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(0.8)(1) + (0.6)(0)=0.8$. Query one favors the first class by 0.2. Query two has margin one. A margin measures separation in score units and needs validation before it can support rejection.

## 4. How far can the winning reference move without losing?

For unit query q and change e to the winning reference, Cauchy–Schwarz bounds the score change. Hold the other references fixed and denote the original cosine gap by g.

$$
|q^\top e|\le\|e\|_2,\qquad \|e\|_2<g\ \Longrightarrow\ \text{winner unchanged}\tag{4}
$$

Measure the displacement after normalization. The bound is sufficient and can be conservative when the change is nearly orthogonal to the query.

**Does one-shot training mean the encoder has seen only one example ever?**

No. The restriction concerns labeled examples of each new class. Earlier representation learning may use many other classes.

### Why the reference count matters

With one reference per class, the negative log probability for query $i$ is $\log\sum_j e^{L_{ij}}-L_{i,j_i^*}$. Differentiating gives the displayed softmax residual. If several references share the correct label, replace the final logit by $\log\sum_{j\in C_i}e^{L_{ij}}$ with $C_i$ the correct reference set. Its derivative distributes the subtraction across those references in proportion to their exponentials.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | softmax confidence | overconfidence | flat probabilities |
| Minimum margin | acceptance rule | ambiguous matches accepted | many queries rejected |

**Strengths**

- New classes need only one reference.
- Gallery updates are inexpensive.

**Limitations**

- An atypical example can shift the whole class.
- A closed gallery forces a choice even on unfamiliar inputs.

**Time and space.** With fixed features, caching needs $O(ch)$ space. Each query needs $O(ch)$ dot-product work and $O(c)$ score storage after embedding.

## 6. Experiment

Keep queries fixed and replace one reference by an atypical sample.

Verify identical cosine and Euclidean predictions after normalization. Inspect errors by true class.

## 7. Problems for review

**1. Can temperature fix a wrong top prediction?**

<details>
<summary>Worked solution</summary>

Scaling all scores by a positive constant leaves their order unchanged.

</details>

**2. Move the damaged reference toward a neighboring class. Who can be harmed?**

<details>
<summary>Worked solution</summary>

Both classes can lose accuracy. The first loses a good representative and the neighbor gains a competing one.

</details>

[Open the problem set](../notebooks/07_one_shot.ipynb) · [Meta-Learning · MAML and Prototypical Networks](../notes/04_meta_learning.md) · [Few-Shot Learning](../notes/05_few_shot.md) · [Zero-Shot Learning](../notes/06_zero_shot.md)

Further reading · [Vinyals et al. · Matching networks](https://arxiv.org/abs/1606.04080)

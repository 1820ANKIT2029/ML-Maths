# 07.5j · Semantic Search and Dense Retrieval

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/54_dense_retrieval.md) · [Lecture](../lectures/54_dense_retrieval.md) · [Notebook](../notebooks/54_dense_retrieval.ipynb)

**Syllabus coverage.** Semantic Search & Dense Retrieval

## 1. How can “fix my bicycle” retrieve a passage about bike repair?

Dense retrieval learns vectors whose dot products predict relevance. A dual encoder can compute passage vectors offline. During training a correct passage competes with other passages in the minibatch.

![paired texts → dual encoders → similarity matrix → rank passages](../diagrams/54_dense_retrieval.svg)

Pair each training question with a relevant passage and include competing passages. Learn a shared ranking geometry, freeze the encoders and rank an independent collection using the same metric.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $Q,D$ | n by d query and passage rows |
| $\tau$ | positive temperature |
| $S$ | n by n scores |
| $P$ | row probabilities |
| $I$ | identity targets |
| $n,d$ | batch size and embedding width |
| $L$ | mean negative log probability of paired passages |

$$
S=QD^\top/\tau,\qquad P=\operatorname{softmax}_{\rm row}(S),\qquad L=-\frac1n\sum_i\log P_{ii}\tag{1}
$$

Assume each query is paired with the passage at its own index. For score row $i$, subtract one at the desired passage from the predicted distribution. Propagate through the dot product.

$$
\nabla_Q L=\frac{(P-I)D}{n\tau},\qquad \nabla_D L=\frac{(P-I)^\top Q}{n\tau}\tag{2}
$$

An overranked negative contributes a positive coefficient to the query gradient. That term alone contributes a step opposite the negative passage vector. The full update also contains all other terms. When several passages are relevant, include all positives in the training signal or mask false negatives.

## 3. A worked example

Use **Query rows** as the left matrix and **Passage transpose** as the right. Predict the shape of **Similarities** and compute the top-left entry.

![Query rows times Passage transpose gives Similarities](../diagrams/matrix/54_dense_retrieval.svg)

$$
\begin{bmatrix}1&0\\1/5&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&3/10\\0&1\end{bmatrix}=\begin{bmatrix}1&3/10\\1/5&53/50\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. Both diagonal scores exceed their row alternatives. Dividing by temperature changes probability confidence without changing the ranking.

## 4. What is the loss if all passages are identical?

Every row is uniform, so loss is $\log n$. Because each row of $P-I$ sums to zero, the query gradient also vanishes when the passage rows coincide.

### How can a duplicate positive distort the objective?

Two identical relevant passage columns receive equal probabilities. If only one is labeled correct it cannot obtain probability above 0.5, giving loss at least $\log2$. Marginalizing over both positives removes that artificial lower bound.

### Which variable is being differentiated?

Write $G=(P-I)/n$. Because $dS=(dQ\,D^\top+Q\,dD^\top)/\tau$, cyclic permutation of the trace gives
$$
dL=\operatorname{tr}(G^\top dS)
=\operatorname{tr}((GD/\tau)^\top dQ)
+\operatorname{tr}((G^\top Q/\tau)^\top dD).
$$
These are gradients for the two embedding arrays. A shared encoder receives both paths. An individual negative has a positive score derivative but changes to other embeddings can offset its effect on the final dot product.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | competition strength | hard negatives dominate | nearly uniform scores |

**Strength.** Document embeddings are reusable across queries.

**Assumptions and limitations.** Keep evaluation queries separate and respect duplicate relevance. Compare against a lexical baseline.

**Time and space.** Batch scoring costs $O(n^2d)$ time and $O(n^2)$ score space.

## 6. Experiment

Check the query gradient with a finite difference and vary temperature on a fixed similarity matrix.

<details>
<summary>Interpret the diagnostic</summary>

The diagonal ranking remains fixed. Confidence increases as temperature drops.

</details>

## 7. Problem set

1. What is the loss if all passages are identical?
2. Use **Query rows** as the left matrix and **Passage transpose** as the right. Predict the shape of **Similarities** and compute the top-left entry.
3. Check the query gradient with a finite difference and vary temperature on a fixed similarity matrix.

[Open the problem set](../notebooks/54_dense_retrieval.ipynb) · [Vector Databases and Indexes](../notes/32_vector_databases.md) · [Hybrid Search](../notes/33_hybrid_search.md)

Further reading · [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) · [Sentence-BERT](https://arxiv.org/abs/1908.10084)

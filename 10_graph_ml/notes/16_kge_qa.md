# 10.3g · Knowledge Graph Embeddings for Question Answering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/16_kge_qa.md) · [Lecture](../lectures/16_kge_qa.md) · [Notebook](../notebooks/16_kge_qa.ipynb)

### 1. The Big Picture (What & Why)

**How can a question retrieve an answer when a graph path is incomplete?**

For a question about an author's birthplace, first link the name to an entity. A text encoder can convert the rest of the question into a query vector. A learned graph score then ranks candidate answer entities, even when some edges are missing.

### 2. How It Works (Intuition & Algorithm)

~~~text
Link the topic entity and encode the question
      |
      v
Compose a question-specific relation with the topic
      |
      v
Score candidate answers and inspect supporting facts
~~~

### 3. Visual / Diagram

![Knowledge Graph Embeddings for Question Answering · The explicit path runs through a city. A question embedding can directly score the country. A high score alone does not prove the path exists.](../diagrams/16_kge_qa.svg)

The explicit path runs through a city. A question embedding can directly score the country. A high score alone does not prove the path exists.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $E$ | n by d complex entity table |
| $h$ | linked topic entity |
| $q$ | complex question embedding |
| $z$ | query representation |
| $s$ | n candidate logits |
| $y_i$ | indicator that candidate i is an answer |

$$
z=h\odot q,\quad s=\operatorname{Re}(\overline E z),\qquad s_i=\operatorname{Re}\sum_j h_jq_j\overline{E_{ij}}\tag{1}
$$

The question encoder projects text into the relation space learned from triples. Each entity row competes as a possible tail. This is a ComplEx-style retrieval head inspired by EmbedKGQA. A real-valued special case uses a diagonal bilinear score.

$$
L=\sum_i[\log(1+e^{s_i})-y_i s_i],\qquad \nabla_q L=\operatorname{diag}(h)E^\top(\sigma(s)-y)\quad\text{for real vectors}\tag{2}
$$

Independent binary targets permit multiple true answers. In the real case $s=E\operatorname{diag}(h)q$. The logit derivative is $\sigma(s)-y$, so multiplying by the transposed linear map gives the stated gradient. For complex vectors let $M=\overline E\operatorname{diag}(h)$. Expanding $\operatorname{Re}(Mq)$ gives $(\operatorname{Re} M)\operatorname{Re} q-(\operatorname{Im} M)\operatorname{Im} q$. Apply the transposes of those two signed matrices to the same residual to learn both parts of the question. Update the question encoder using these gradients. Decide whether to freeze graph embeddings. Evaluate entity linking separately from answer ranking.

#### Worked example

Multiply **Answer embeddings** by **Composed query**. Predict the shape of **Answer logits** and compute its top-left entry.

![Answer embeddings times Composed query gives Answer logits](../diagrams/matrix/16_kge_qa.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}2\\-1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1)=2$. Candidate one scores two and candidate three scores one. If a type filter excludes the first candidate, the third becomes the best remaining answer. A wrong filter can destroy recall.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Candidate count | retrieval breadth | true answer excluded | costly reranking |

**Strength.** Learned similarities can recover partially supported answers.

**Assumptions and limitations.** Graph incompleteness and incorrect topic linking both affect accuracy. Separate train and test facts before pretraining for a missing-fact benchmark.

**Time and space.** Given a query, dense ranking costs $O(nd)$ time and $O(nd)$ stored entity features. A top-k heap adds $O(n\log k)$ work.

### 6. Practical Checks & Companion Notebook

**Experiment.** Keep answer embeddings fixed. Change the linked topic, then remove the highest-scoring candidate with a type mask.

**Sanity check.** Different topic vectors should change the ranking. Inspect the original scores of excluded entities.

[Open the problem set](../notebooks/16_kge_qa.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why can two answers both be correct even if only one ranks first?**

<details>
<summary>Worked solution</summary>

Questions can have a set of answers. Independent binary losses and set recall expose omissions hidden by a top-one metric.

</details>

**Related topics.** [ComplEx](../notes/12_complex.md) · [KG-BERT · Triple Classification from Text](../notes/15_kgbert.md) · [OpenKE and PyKEEN · Reproducible Link Prediction](../notes/17_kge_toolkits.md)

Further reading · [EmbedKGQA](https://aclanthology.org/2020.acl-main.412/) · [ComplEx](https://arxiv.org/abs/1606.06357)

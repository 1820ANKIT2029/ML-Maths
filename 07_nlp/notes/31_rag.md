# 07.4a · Retrieval-Augmented Generation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/31_rag.md) · [Lecture](../lectures/31_rag.md) · [Notebook](../notebooks/31_rag.ipynb)

### 1. The Big Picture (What & Why)

**Why can a correct passage still lead to a wrong answer?**

RAG retrieves external evidence for a generator. An answer can fail because the passage was missing, because ranking buried it or because the generator ignored it. Evaluate these stages separately.

### 2. How It Works (Intuition & Algorithm)

~~~text
query
   |
   +--> retrieve passages
   |
   +--> condition generator
   |
   +--> check evidence
~~~

Chunk and index the permitted corpus. Retrieve passages for a held-out query, rerank them and provide their source IDs to the generator. Check each answer against the text it cites.

### 3. Visual / Diagram

![query → retrieve passages → condition generator → check evidence](../diagrams/31_rag.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $D$ | k by d passage vectors |
| $q$ | query column |
| $a$ | retrieval probabilities |
| $G$ | k by c conditional answer probabilities |
| $p$ | answer distribution |
| $y$ | index of observed answer |
| $k,c$ | retained passage count and number of possible answers |

$$
a=\operatorname{softmax}(Dq),\qquad p=G^\top a\tag{1}
$$

In a sequence-level mixture each selected passage is a possible latent source. Sum conditional probabilities weighted by the normalized retrieval prior. For observed answer $y$, Bayes' rule assigns posterior credit to each source.

$$
p_y=\sum_i a_iG_{iy},\qquad p(i\mid y,q)=\frac{a_iG_{iy}}{p_y}\tag{2}
$$

This requires $p_y>0$. Naive pipelines concatenate top passages into a prompt, which need not implement this mixture. Advanced designs rewrite queries or rerank passages. Modular designs route among sources and can retrieve again after an evidence check.

#### Worked example

Use **Answer transpose** as the left matrix and **Retriever prior** as the right. Predict the shape of **Answer probabilities** and compute the top-left entry.

![Answer transpose times Retriever prior gives Answer probabilities](../diagrams/matrix/31_rag.svg)

$$
\begin{bmatrix}9/10&1/5\\1/10&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5\\2/5\end{bmatrix}=\begin{bmatrix}31/50\\19/50\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(3/5) + (1/5)(2/5)=31/50$. The first answer has probability 0.62. Given that answer, passage one receives posterior mass $0.54/0.62$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Top k | passages supplied | missing evidence | context distraction |

**Strength.** Evidence can be updated independently.

**Assumptions and limitations.** Check source permissions and passage recall. A citation can point to irrelevant text.

**Time and space.** Scoring $N$ dense vectors costs $O(Nd)$ and storage $O(Nd)$ before generation.

### 6. Practical Checks & Companion Notebook

**Experiment.** Vary retrieval confidence and compare the answer probability with posterior credit for passage one.

**Sanity check.** The posterior should exceed the prior inside the interval because passage one supports the answer more strongly.

[Open the problem set](../notebooks/31_rag.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can the first answer outrank the second with weak retrieval?**

<details>
<summary>Worked answer</summary>

If the first passage gets mass $u$, the first answer gets $0.2+0.7u$. It wins above $u=3/7$.

</details>

**Related topics.** [Hybrid Search](../notes/33_hybrid_search.md) · [Hallucination Detection and Mitigation](../notes/34_hallucination.md)

Further reading · [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) · [RAG survey](https://arxiv.org/abs/2312.10997)

# 14.4 · Embeddings and Semantic Search

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_semantic_search.md) · [Lecture](../lectures/04_semantic_search.md) · [Notebook](../notebooks/04_semantic_search.ipynb)

### 1. The Big Picture (What & Why)

**Why might a search for bike repairs find a document about fixing bicycles?**

An embedding represents an item as a vector. Semantic search ranks candidate vectors by similarity to a query. A representation trained on paraphrases can bridge vocabulary gaps that exact word matching misses.

**Real-world analogy.** A librarian places books about related ideas on neighboring shelves, even if the titles use different words.

**Best used for.** Retrieving passages, matching support tickets, finding duplicate questions and recommending items with useful descriptions.

### 2. How It Works (Intuition & Algorithm)

~~~text
Encode documents once and retain identifiers and metadata
      |
      v
Encode queries in a compatible space and normalize vectors
      |
      v
Score eligible candidates, rank them and measure retrieval quality
~~~

| Concept | How it works and what to check |
|---|---|
| **1. Token and sentence vectors** | Token vectors describe individual positions. Pooling or a dedicated encoder gives a fixed-size passage vector. |
| **2. Bi-encoders** | Encode query and document independently so the document side can be precomputed. |
| **3. Contrastive training** | Increase similarity of paired examples relative to competing candidates. |
| **4. Cosine and dot product** | Normalize when length is irrelevant. Preserve norms only when the scoring model was trained to use them. |
| **5. Chunking and metadata** | Index coherent passages with source identifiers, locations, timestamps and access constraints. |
| **6. Exact nearest neighbors** | Use exhaustive scoring as the correctness baseline for manageable collections. |
| **7. Approximate indexes** | Graph or partition-based search trades coverage for response speed. Compare with exact neighbors. |
| **8. Hybrid retrieval** | Combine lexical and semantic evidence, especially for identifiers and rare terms. |
| **9. Reranking and evaluation** | Rescore a shortlist with a joint query–passage model and report relevance recall and ranking quality. |

### 3. Visual / Diagram

![Embeddings and Semantic Search · The best vector match can be a related topic with the wrong entity, number or date.](../diagrams/04_semantic_search.svg)

The best vector match can be a related topic with the wrong entity, number or date.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $E$ | n by d document embedding matrix |
| $Q$ | m by d query embedding matrix |
| $D_E,D_Q$ | diagonal matrices of positive row norms |
| $S$ | m by n cosine similarities |
| $k$ | number of returned candidates |

$$
S=(D_Q^{-1}Q)(D_E^{-1}E)^\top,\qquad S_{ij}=\frac{q_i^\top e_j}{\|q_i\|_2\|e_j\|_2}\tag{1}
$$

Normalize each row once. Here $q_i$ and $e_j$ are the query and document vectors represented by their respective rows. A batch of dot products now scores all pairs. A zero vector has no cosine direction, so route unsupported queries to a fallback. Sort each row in descending order after restricting candidates to those the user may access.

$$
L=-\frac1m\sum_i\log\frac{\exp(S_{i,j_i}/\tau)}{\sum_{j=1}^{n}\exp(S_{ij}/\tau)},\qquad \frac{\partial L}{\partial S_{ij}}=\frac{P_{ij}-\mathbf1[j=j_i]}{m\tau}\tag{2}
$$

For training, let $j_i$ identify one relevant item and P be row softmax of scores divided by positive temperature $\tau$. The gradient raises its relative score and lowers competitors. Multiple valid matches require adjusted labels to avoid penalizing relevant items. Serving uses the learned scores without this update.

#### Worked example

Multiply **Unit queries** by **Documents transposed**. Predict the shape of **Cosine matrix** and work out its first entry.

![Unit queries times Documents transposed gives Cosine matrix](../diagrams/matrix/04_semantic_search.svg)

$$
\begin{bmatrix}1&0\\0.6&0.8\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0&0.8\\0&1&0.6\end{bmatrix}=\begin{bmatrix}1&0&0.8\\0.6&0.8&0.96\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. The second query matches document three with score 0.96. Its nearest competitor scores 0.8, leaving a margin of 0.16. The highest coordinate alone would have selected document two.

#### When do cosine and Euclidean retrieval agree?

Expand the distance between two unit vectors u and v. Each self-dot product equals one.

$$
\|u-v\|_2^2=u^\top u+v^\top v-2u^\top v=2-2u^\top v\tag{4}
$$

Sorting by ascending distance equals sorting by descending cosine. Without normalization vector length can change the ordering.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Top k | retrieved depth | misses supporting passages | increases downstream work |
| Similarity cutoff | minimum match strength | accepts weak matches | rejects valid paraphrases |

**Strengths**

- Document embeddings can be cached.
- Semantic similarity can recover paraphrases.

**Limitations**

- Exact identifiers may be lost.
- Approximate indexing can miss true neighbors.

**Time and space.** Exact batch scoring costs $O(mnd)$ work, $O(nd)$ index space and $O(mn)$ memory if all scores are kept. Chunked scoring can retain only the leading k per query.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare lexical overlap and a small hand-built concept embedding on paraphrases and identifiers. Inspect ambiguous rankings.

**Sanity check.** Verify dot-product rankings against Euclidean distances on unit rows. Keep the concept mapping fixed before scoring the queries.

[Open the problem set](../notebooks/04_semantic_search.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is a cosine score a probability that a passage is relevant?**

<details>
<summary>Worked solution</summary>

No. It is an angle-based score. Estimate relevance probabilities with held-out judgments if a decision requires them.

</details>

**Related topics.** [Generative AI Foundations](../notes/01_foundations.md) · [Retrieval-Augmented Generation](../notes/05_rag.md) · [Multimodal Generative AI](../notes/07_multimodal_genai.md)

Further reading · [Sentence-BERT](https://arxiv.org/abs/1908.10084) · [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)

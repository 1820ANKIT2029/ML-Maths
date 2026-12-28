# 07.4b · Vector Databases and Indexes

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/32_vector_databases.md) · [Lecture](../lectures/32_vector_databases.md) · [Notebook](../notebooks/32_vector_databases.ipynb)

### 1. The Big Picture (What & Why)

**What accuracy is traded for a faster neighbor search?**

A vector index organizes embedding rows so a query can inspect a small candidate set. A database also manages records and metadata. An approximate search can miss the true nearest item.

### 2. How It Works (Intuition & Algorithm)

~~~text
embed records
   |
   +--> build index
   |
   +--> probe candidates
   |
   +--> rank and filter
~~~

Embed records with a fixed encoder and attach stable IDs and metadata. Compute exact neighbors on a small benchmark, then tune candidate search against that reference before measuring speed.

### 3. Visual / Diagram

![embed records → build index → probe candidates → rank and filter](../diagrams/32_vector_databases.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $D$ | N by d records |
| $q$ | d query |
| $s$ | inner products |
| $I_k$ | exact top k |
| $J_k$ | approximate top k |
| $N,d$ | record count and embedding dimension |
| $k$ | number of neighbors requested |

$$
s=Dq,\qquad \|D_i-q\|^2=\|D_i\|^2+\|q\|^2-2s_i\tag{1}
$$

Here $D_i$ denotes row $i$ written as a column. For unit rows and query the squared distance becomes $2-2s_i$. For recall use $1\le k$ no larger than the eligible record count and fix a common tie-breaking rule. Compare an approximate index with exhaustive search under the same metric and metadata filter.

$$
\operatorname{Recall@}k=\frac{|I_k\cap J_k|}{k}\tag{2}
$$

An inverted file probes selected clusters. A graph index traverses neighboring vectors. Faiss is an indexing library. Pinecone, Weaviate, Chroma, Qdrant and Milvus offer vector storage and retrieval systems. Compare them on the same recall target, latency distribution, filter selectivity and update workload. For example, compare recall at ten for a fixed latency budget before testing index updates and filtered queries.

#### Worked example

Use **Database** as the left matrix and **Query** as the right. Predict the shape of **Scores** and compute the top-left entry.

![Database times Query gives Scores](../diagrams/matrix/32_vector_databases.svg)

$$
\begin{bmatrix}1&0\\4/5&3/5\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}1\\4/5\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. All rows have unit length. The first two are nearest, at squared distances zero and 0.4.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Probe count | clusters visited | low recall | high latency |

**Strength.** Candidate selection can reduce comparisons.

**Assumptions and limitations.** Changing embedding models can invalidate an index. Store model versions.

**Time and space.** Exact search takes $O(Nd)$ work and space. Rescoring $m$ candidates takes $O(md)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Build a small coarse index and expand the number of probed clusters. Compare neighbors with exact dot-product search.

**Sanity check.** At full coverage recall must equal one. This experiment counts candidates without timing a production database.

[Open the problem set](../notebooks/32_vector_databases.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does perfect index recall guarantee useful answers?**

<details>
<summary>Worked answer</summary>

No. An index can reproduce every exact neighbor of an embedding that captures topic poorly. Relevance requires separate labels.

</details>

**Related topics.** [Hybrid Search](../notes/33_hybrid_search.md) · [Semantic Search and Dense Retrieval](../notes/54_dense_retrieval.md)

Further reading · [Billion-Scale Similarity Search with GPUs](https://arxiv.org/abs/1702.08734)

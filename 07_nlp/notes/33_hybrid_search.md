# 07.4c · Hybrid Search

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/33_hybrid_search.md) · [Lecture](../lectures/33_hybrid_search.md) · [Notebook](../notebooks/33_hybrid_search.ipynb)

### 1. The Big Picture (What & Why)

**How do we combine exact names with paraphrase matching?**

BM25 can recover an exact product identifier while dense passage retrieval (DPR) can match alternate phrasing. Hybrid search combines their candidates before final ranking.

### 2. How It Works (Intuition & Algorithm)

~~~text
query
   |
   +--> sparse and dense ranks
   |
   +--> align document IDs
   |
   +--> fuse rankings
~~~

Run the same query through a lexical index and a dual encoder. Join the candidate lists by document ID, then combine calibrated scores or rank contributions and evaluate against relevance judgments.

### 3. Visual / Diagram

![query → sparse and dense ranks → align document IDs → fuse rankings](../diagrams/33_hybrid_search.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $S$ | N by 2 calibrated scores |
| $w$ | two mixture weights |
| $r_{ij}$ | one-based rank of item i in list j |
| $c$ | positive rank offset |
| $\lambda$ | lexical score fraction |
| $R$ | document by list rank contributions |
| $s$ | one combined score per document |

$$
s=Sw,\quad w=(\lambda,1-\lambda)^\top,\quad 0\le\lambda\le1\tag{1}
$$

Raw BM25 and DPR inner products use different scales. Calibrate on held-out queries or combine ranks instead. In reciprocal rank fusion each list contributes a decreasing function of rank. Missing items contribute zero.

$$
R_{ij}=\frac{\mathbf1[i\text{ retrieved by }j]}{c+r_{ij}},\qquad s_{\rm RRF}=R\mathbf1\tag{2}
$$

Evaluate the fraction only for present items. Swapping two adjacent ranks changes their contribution by $1/((c+r)(c+r+1))$. A larger offset makes top ranks less dominant.

#### Worked example

Use **Calibrated scores** as the left matrix and **Mixture** as the right. Predict the shape of **Fused scores** and compute the top-left entry.

![Calibrated scores times Mixture gives Fused scores](../diagrams/matrix/33_hybrid_search.svg)

$$
\begin{bmatrix}1&1/10\\3/10&9/10\\7/10&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}11/20\\3/5\\7/10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (1/10)(1/2)=11/20$. Item three scores 0.7, beating 0.55 and 0.6 although it tops neither individual list.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Sparse weight | literal emphasis | missed identifiers | missed synonyms |

**Strength.** The two sources can recover complementary evidence.

**Assumptions and limitations.** Merge by stable IDs before ranking. Evaluate queries unseen during calibration.

**Time and space.** Fusing $m$ retrieved entries takes expected $O(m)$ aggregation and $O(m\log m)$ sorting.

### 6. Practical Checks & Companion Notebook

**Experiment.** Sweep the sparse weight and find the winning document in each region.

**Sanity check.** The compromise item should win at equal weights. Compare the endpoints to either retriever alone.

[Open the problem set](../notebooks/33_hybrid_search.ipynb)

### 7. Interview / Exam One-Liners & Connections

**When does item one beat item three?**

<details>
<summary>Worked answer</summary>

Solve $0.1+0.9\lambda>0.7$. The switch occurs above $2/3$.

</details>

**Related topics.** [BM25](../notes/13_bm25.md) · [Semantic Search and Dense Retrieval](../notes/54_dense_retrieval.md)

Further reading · [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) · [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)

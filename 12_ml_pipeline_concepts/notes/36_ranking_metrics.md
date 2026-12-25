# 12.11d · Ranking and Retrieval

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/36_ranking_metrics.md) · [Lecture](../lectures/36_ranking_metrics.md) · [Notebook](../notebooks/36_ranking_metrics.ipynb)

### 1. The Big Picture (What & Why)

**Why does the same set of results get a different score after reordering?**

Users see the first positions first. Give more credit to relevant results near the top when the cost of inspecting another result matters.

### 2. How It Works (Intuition & Algorithm)

~~~text
Sort candidates within each query
      |
      v
Turn relevance grades into gains and discount by rank
      |
      v
Normalize by the best possible order and average across queries
~~~

| Method or check | How to use it |
|---|---|
| **Precision at k** | Hits divided by k. |
| **Recall at k** | Hits divided by all known relevant items. |
| **MRR** | Average reciprocal first-hit rank, using zero for a miss. |
| **MAP** | Average query AP, summing precision at hit ranks divided by all relevant items for each query. |
| **NDCG at k** | Normalize discounted gain by the ideal list. |

### 3. Visual / Diagram

![Ranking and Retrieval · Moving a good result from second to first gains more than moving it from fifth to fourth.](../diagrams/36_ranking_metrics.svg)

Moving a good result from second to first gains more than moving it from fifth to fourth.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $r_{qi}$ | nonnegative grade at position i for query q |
| $G$ | query by k gain matrix |
| $d$ | length k vector of position discounts |
| $z_q$ | maximum possible discounted gain for q over the judged pool |
| $k$ | evaluation cutoff |

$$
G_{qi}=2^{r_{qi}}-1,\quad d_i=\frac1{\log_2(i+1)},\quad \mathrm{DCG}=Gd\tag{1}
$$

Each row dot product measures one list. Sort all known grades in descending order to get the ideal gain z. Swapping a larger gain into an earlier position cannot decrease the score.

$$
\mathrm{NDCG}=\operatorname{diag}(z)^{-1}Gd\tag{2}
$$

This vector has one entry per query with positive ideal score. Define how zero-ideal queries and ties are handled. Incomplete relevance judgments can penalize a system that finds new relevant documents.

#### Worked example

Multiply **Binary gains** by **Rounded discounts**. Predict the shape of **Discounted gains** and compute its top-left entry.

![Binary gains times Rounded discounts gives Discounted gains](../diagrams/matrix/36_ranking_metrics.svg)

$$
\begin{bmatrix}1&0&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\631/1000\\1/2\end{bmatrix}=\begin{bmatrix}1\\1/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(631/1000) + (0)(1/2)=1$. Both queries have one relevant result in the top three. If that is the only relevant item in each pool, the ideal scores are one and normalized scores are one and one half.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Cutoff k | inspection depth | misses deeper hits | credits unseen results |

**Strength.** Per-query normalization makes very different lists comparable.

**Assumptions and limitations.** Discounts encode an assumption about user attention.

**Time and space.** Sorting m candidates costs $O(m\log m)$ per query with $O(m)$ storage. Scoring sorted lists is linear in k.

### 6. Practical Checks & Companion Notebook

**Experiment.** Move one hit through a five-result list and compare three metrics.

**Sanity check.** Precision at five stays fixed while reciprocal rank and discounted gain fall.

[Open the problem set](../notebooks/36_ranking_metrics.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does precision at five distinguish the first rank from the fifth?**

<details>
<summary>Worked solution</summary>

No. Both contribute one hit. Reciprocal rank distinguishes them if it is the first hit.

</details>

**Related topics.** [Classification Metrics and Calibration](../notes/33_classification_metrics.md) · [Evaluating Generated Text](../notes/37_generation_metrics.md)

Further reading · [Ranking](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html) · [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

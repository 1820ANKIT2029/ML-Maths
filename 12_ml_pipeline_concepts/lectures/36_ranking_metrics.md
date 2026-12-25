# 12.11d · Ranking and Retrieval

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/36_ranking_metrics.md) · [Lecture](../lectures/36_ranking_metrics.md) · [Notebook](../notebooks/36_ranking_metrics.ipynb)

**Syllabus coverage.** Ranking & Retrieval (5 metrics)

## 1. Why does the same set of results get a different score after reordering?

Users see the first positions first. Give more credit to relevant results near the top when the cost of inspecting another result matters.

![Ranking and Retrieval · Moving a good result from second to first gains more than moving it from fifth to fourth.](../diagrams/36_ranking_metrics.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Binary gains** by **Rounded discounts**. Predict the shape of **Discounted gains** and compute its top-left entry.

![Binary gains times Rounded discounts gives Discounted gains](../diagrams/matrix/36_ranking_metrics.svg)

$$
\begin{bmatrix}1&0&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\631/1000\\1/2\end{bmatrix}=\begin{bmatrix}1\\1/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(631/1000) + (0)(1/2)=1$. Both queries have one relevant result in the top three. If that is the only relevant item in each pool, the ideal scores are one and normalized scores are one and one half.

### What is the exact effect of swapping positions?

Let gains u and v occur at earlier i and later j. Subtract their original contributions from the swapped contributions.

$$
\Delta\mathrm{DCG}=(v-u)(d_i-d_j)\tag{4}
$$

A larger gain v benefits more when the discount difference is large.

## 4. Does precision at five distinguish the first rank from the fifth?

No. Both contribute one hit. Reciprocal rank distinguishes them if it is the first hit.

### When use reciprocal rank?

When finding one correct answer quickly is the goal. It ignores all hits after the first.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Cutoff k | inspection depth | misses deeper hits | credits unseen results |

**Strength.** Per-query normalization makes very different lists comparable.

**Assumptions and limitations.** Discounts encode an assumption about user attention.

**Time and space.** Sorting m candidates costs $O(m\log m)$ per query with $O(m)$ storage. Scoring sorted lists is linear in k.

| Method or check | How to use it |
|---|---|
| **Precision at k** | Hits divided by k. |
| **Recall at k** | Hits divided by all known relevant items. |
| **MRR** | Average reciprocal first-hit rank, using zero for a miss. |
| **MAP** | Average query AP, summing precision at hit ranks divided by all relevant items for each query. |
| **NDCG at k** | Normalize discounted gain by the ideal list. |

## 6. Experiment

Move one hit through a five-result list and compare three metrics.

<details>
<summary>Worked solution</summary>

Precision at five stays fixed while reciprocal rank and discounted gain fall.

</details>

## 7. Problem set

1. Does precision at five distinguish the first rank from the fifth?
2. When use reciprocal rank?
3. Move one hit through a five-result list and compare three metrics.

[Open the problem set](../notebooks/36_ranking_metrics.ipynb) · [Classification Metrics and Calibration](../notes/33_classification_metrics.md) · [Evaluating Generated Text](../notes/37_generation_metrics.md)

Further reading · [Ranking](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html) · [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

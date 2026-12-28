# 10.3h · OpenKE and PyKEEN · Reproducible Link Prediction

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/17_kge_toolkits.md) · [Lecture](../lectures/17_kge_toolkits.md) · [Notebook](../notebooks/17_kge_toolkits.ipynb)

**Syllabus coverage.** OpenKE, PyKEEN

## 1. Why can two toolkits report different ranks for the same embeddings?

OpenKE and PyKEEN support knowledge graph embedding experiments. They separate data preparation, scoring, optimization and evaluation. To compare results, fix the triples, ID mappings, candidate sets, score direction, tie policy and filtering rules.

![OpenKE and PyKEEN · Reproducible Link Prediction · Another known fact scores above the target. Remove that competing fact for filtered evaluation, retain the gold answer and keep the unknown candidate.](../diagrams/17_kge_toolkits.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $T$ | m by three integer triples in head relation tail order |
| $P$ | column permutation matrix |
| $s_i$ | candidate score with larger better |
| $g$ | gold index |
| $F$ | known true answers excluding g |
| $r_q$ | rank for query q |
| $N$ | query count |

$$
P=\begin{bmatrix}1&0&0\\0&0&1\\0&1&0\end{bmatrix},\qquad T_{\rm OpenKE}=TP,\qquad T_{\rm PyKEEN}=T\tag{1}
$$

OpenKE's train2id file starts with the count, followed by head, tail and relation IDs. PyKEEN mapped triples use head, relation and tail. Preserve explicit mappings across splits. Choose a model and objective, for example a margin loss $[\gamma-s^++s^-]_+$ for positive and corrupted scores with margin $\gamma$. Negate distances if necessary.

$$
r_q=1+\sum_{i\notin F\cup\{g\}}\left(\mathbf1[s_i>s_g]+\tfrac12\mathbf1[s_i=s_g]\right),\qquad \mathrm{MRR}=\frac1N\sum_{q=1}^N\frac1{r_q}\tag{2}
$$

With $a$ higher-scoring competitors and $b$ tied competitors, the gold candidate occupies a position from $a+1$ through $a+b+1$. Their arithmetic mean is $a+1+b/2$. Use that midrank before taking the reciprocal. Averaging the reciprocals of the possible positions would give a different metric. Hits at K averages the indicator that rank is at most K. Filter other known facts only in evaluation with the appropriate split-specific fact set. Use validation for model selection. Record head and tail results, random seeds and negative sampler settings.

## 3. A worked example

Multiply **Head relation tail** by **Column permutation**. Predict the shape of **Head tail relation** and compute its top-left entry.

![Head relation tail times Column permutation gives Head tail relation](../diagrams/matrix/17_kge_toolkits.svg)

$$
\begin{bmatrix}2&0&4\\4&1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0&0\\0&0&1\\0&1&0\end{bmatrix}=\begin{bmatrix}2&4&0\\4&3&1\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (0)(0) + (4)(0)=2$. The first row becomes (2,4,0). Applying the same permutation twice restores the input. An ID that is in range as both an entity and a relation can hide a column-order bug.

### How does filtering a higher-scoring fact affect a tied rank?

The gold score is 0.8. One other true fact scores 0.9, an unknown competitor scores 0.8 and another scores 0.7. Use average tie ranks.

$$
r_{\rm raw}=1+1+0.5=2.5,\qquad r_{\rm filtered}=1+0.5=1.5\tag{4}
$$

For this single query reciprocal rank changes from 0.4 to two thirds. This increase reflects evaluation policy alone.

## 4. Why must the gold candidate stay in the filtered list?

Its own score defines the reference rank. Filter every other known answer while restoring the current target even if it is in the truth set.

### Is mean reciprocal rank the reciprocal of mean rank?

Ranks one and three give MRR two thirds. Their mean rank is two, whose reciprocal is one half.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Negative count | corruptions per positive | weak contrast | higher cost and false negatives |

**Strength.** Controlled evaluation makes toolkit comparisons interpretable.

**Assumptions and limitations.** Candidate restrictions and tie rules can change rank without changing the model.

**Time and space.** For N queries, n entities and d-dimensional diagonal scoring, exhaustive evaluation costs $O(Nnd)$ work. Streaming a query needs $O(n)$ score storage beyond embeddings.

## 6. Experiment

Round-trip integer triples through the two conventions and implement filtered midranks directly. The exercise needs neither toolkit installed.

<details>
<summary>Worked solution</summary>

Verify the original column order and the 2.5 to 1.5 rank change before comparing metrics.

</details>

## 7. Problem set

1. Why must the gold candidate stay in the filtered list?
2. Is mean reciprocal rank the reciprocal of mean rank?
3. Round-trip integer triples through the two conventions and implement filtered midranks directly. The exercise needs neither toolkit installed.

[Open the problem set](../notebooks/17_kge_toolkits.ipynb) · [TransE, TransR and TransH](../notes/10_translations.md) · [DistMult](../notes/13_distmult.md) · [Knowledge Graph Embeddings for Question Answering](../notes/16_kge_qa.md)

Further reading · [OpenKE](https://github.com/thunlp/OpenKE) · [PyKEEN](https://pykeen.readthedocs.io/en/stable/)

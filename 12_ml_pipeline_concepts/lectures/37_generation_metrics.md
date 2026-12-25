# 12.11e · Evaluating Generated Text

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/37_generation_metrics.md) · [Lecture](../lectures/37_generation_metrics.md) · [Notebook](../notebooks/37_generation_metrics.ipynb)

**Syllabus coverage.** NLP / Generation (11 metrics)

## 1. Why should repeating a correct word ten times earn little credit?

A reference can support only a limited number of matches. Clipping prevents repeated words from inflating precision. A length penalty discourages very short answers that contain only easy matches.

![Evaluating Generated Text · Exact token precision can be one for a prefix. The penalty approaches one as the prefix approaches the reference length.](../diagrams/37_generation_metrics.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $c,r$ | total candidate and effective reference lengths |
| $m_{ig},h_{ig}$ | candidate count and largest single-reference count of phrase g for sentence i |
| $p_j$ | clipped precision for phrases of j tokens |
| $w$ | nonnegative order weights summing to one |
| $L$ | systems by orders matrix of log precisions |

$$
p_j=\frac{\sum_i\sum_{g:\,|g|=j}\min(m_{ig},h_{ig})}{\sum_i\sum_{g:\,|g|=j}m_{ig}},\quad BP=\exp(\min(0,1-r/c))\tag{1}
$$

For each candidate use the closest reference length, breaking ties toward the shorter reference. The length penalty BP is one for sufficiently long output. Multiplying powers of precision becomes a dot product in log space.

$$
\log\mathbf{BLEU}=\log\mathbf{BP}+Lw,\qquad L_{sj}=\log p_{sj}\tag{2}
$$

Here s indexes systems. An unsmoothed zero precision at a positively weighted order gives zero BLEU. Handle empty outputs and missing orders explicitly. Different tokenization or smoothing can invalidate score comparisons.

## 3. A worked example

Multiply **Log precisions** by **Order weights**. Predict the shape of **Weighted log scores** and compute its top-left entry.

![Log precisions times Order weights gives Weighted log scores](../diagrams/matrix/37_generation_metrics.svg)

$$
\begin{bmatrix}-1/5&-4/5\\-2/5&-2/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}-1/2\\-2/5\end{bmatrix}\tag{3}
$$

The first entry is $(-1/5)(1/2) + (-4/5)(1/2)=-1/2$. At equal lengths exponentiation yields about 0.607 and 0.670. More consistent phrase overlap wins here despite worse unigram precision.

### How does clipping handle repetition?

Suppose a candidate contains a single token repeated m times and the reference contains it once. For positive m the numerator saturates.

$$
p_1=\min(m,1)/m=1/m\tag{4}
$$

Repeating a supported word reduces its precision even without a length penalty.

## 4. Can we average sentence BLEU to obtain corpus BLEU?

Generally no. Corpus BLEU pools counts before taking ratios, logs and the brevity penalty.

### Why pair automatic scoring with human review?

A negation can reverse meaning while preserving almost every phrase. Inspect correctness and usefulness independently.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Maximum order | phrase length | ignores word order | sparse matches |

**Strength.** Clipped counts are transparent and inexpensive.

**Assumptions and limitations.** Valid paraphrases may share few surface words. Overlap cannot establish factual correctness.

**Time and space.** For fixed maximum order and reference count, hashing costs expected linear time in tokens and space proportional to distinct phrases.

| Method or check | How to use it |
|---|---|
| **BLEU** | Geometric mean of clipped precisions with brevity penalty. |
| **ROUGE-N** | Measure reference phrase recall. |
| **ROUGE-L** | Compare longest common subsequences. |
| **METEOR** | Align words and penalize fragmented matches. |
| **chrF** | Combine character n-gram precision and recall. |
| **BERTScore** | Align contextual token vectors by similarity. |
| **Perplexity** | Exponentiate mean negative reference log probability under fixed tokenization. |
| **Exact match** | Compare complete normalized strings. |
| **Token F1** | Take the harmonic mean of multiset precision and recall. |
| **Distinct-n** | Measure unique phrase fraction for diversity. |
| **Word error rate** | Divide edit distance by reference length. |

## 6. Experiment

Compare a prefix, a repetition and a complete answer with a two-order BLEU calculation.

<details>
<summary>Worked solution</summary>

The exact match earns one. The prefix loses credit despite perfect clipped precision.

</details>

## 7. Problem set

1. Can we average sentence BLEU to obtain corpus BLEU?
2. Why pair automatic scoring with human review?
3. Compare a prefix, a repetition and a complete answer with a two-order BLEU calculation.

[Open the problem set](../notebooks/37_generation_metrics.ipynb) · [Ranking and Retrieval](../notes/36_ranking_metrics.md) · [Statistical Tests for Model Comparison](../notes/38_paired_tests.md)

Further reading · [BLEU](https://aclanthology.org/P02-1040/) · [ROUGE](https://aclanthology.org/W04-1013/) · [BERTScore](https://arxiv.org/abs/1904.09675) · [NLPmetrics](https://huggingface.co/docs/evaluate/index)

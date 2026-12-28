# 07.5d · Question Answering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/48_question_answering.md) · [Lecture](../lectures/48_question_answering.md) · [Notebook](../notebooks/48_question_answering.ipynb)

**Syllabus coverage.** QA

## 1. Why can two individually plausible boundaries fail to make an answer?

Extractive QA locates an answer inside a passage. A start predictor and an end predictor may prefer an impossible ordering. A constrained decoder chooses a valid pair and can compare it with an abstention score.

![question and passage → token states → boundary logits → valid answer span](../diagrams/48_question_answering.svg)

Align annotated answers to token positions. Encode question and passage together, compute boundary scores, discard invalid pairs and convert the winning indices back to original text offsets.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | T by d passage states |
| $W$ | d by 2 boundary weights |
| $s,e$ | start and end logits |
| $L$ | maximum span length |
| $S$ | T by T candidate score matrix |
| $i,j$ | inclusive start and end token indices |

$$
[s,e]=HW,\qquad S=s\mathbf1^\top+\mathbf1e^\top\tag{1}
$$

Under independent start and end softmaxes, the log probability of span $(i,j)$ is $s_i+e_j$ minus two log normalizers shared by all pairs. Mask impossible entries before maximizing.

$$
(\hat i,\hat j)=\arg\max_{i\le j<i+L} S_{ij}\tag{2}
$$

Train by adding cross entropies at the annotated boundaries. For unanswerable examples reserve a null alternative and calibrate the margin on validation questions. Generative QA can compose new text but requires evidence verification.

## 3. A worked example

Use **Passage rows** as the left matrix and **Boundary weights** as the right. Predict the shape of **Start and end** and compute the top-left entry.

![Passage rows times Boundary weights gives Start and end](../diagrams/matrix/48_question_answering.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3&0\\0&2\end{bmatrix}=\begin{bmatrix}3&0\\0&2\\3&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3) + (0)(0)=3$. Start scores are 3, 0, 3 and end scores 0, 2, 2. Several spans tie at five. State whether shorter or earlier spans break ties.

## 4. Can a larger length cap reduce the best raw score?

No. The feasible set only expands. Exact match can still fall if a longer incorrect span becomes feasible.

### How many spans survive a length limit?

For five tokens there are $5+4+3+2+1=15$ spans. A cap of two keeps $5+4=9$. In general a cap $L\le T$ leaves $LT-L(L-1)/2$ candidates.

### Which normalizer cancels?

With $T\ge1$ tokens and integer cap $L\ge1$, put $m=\min(L,T)$. For length $k$ the start may be any index from one through $T-k+1$. Summing over $k=1,\ldots,m$ gives $mT-m(m-1)/2$. An independent start and end law assigns some mass to invalid pairs. Conditioning on the feasible set $\mathcal A$ gives
$$
P(i,j\mid \mathcal A)=\frac{\exp(s_i+e_j)}{\sum_{(a,b)\in\mathcal A}\exp(s_a+e_b)},\quad (i,j)\in\mathcal A.
$$
For finite logits this denominator is positive and common to all allowed spans. Its value changes with the cap even though the best raw score cannot fall. In the three-token example the maximizing spans are $(1,2),(1,3),(3,3)$ with no length restriction. Only $(3,3)$ survives a one-token cap.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Maximum answer length | span search | truncated answers | irrelevant context |

**Strength.** Extracted answers keep source offsets.

**Assumptions and limitations.** Independent endpoints do not model every span interaction. Preserve offsets through tokenization.

**Time and space.** Width-limited search takes $O(TL)$ time and $O(T)$ space with streamed candidates.

## 6. Experiment

Enumerate answer spans under increasing caps. Compare the original logits with a second example favoring a late endpoint.

<details>
<summary>Interpret the diagnostic</summary>

The best valid score cannot decrease as the cap grows. Inspect which spans tie for the maximum.

</details>

## 7. Problem set

1. Can a larger length cap reduce the best raw score?
2. Use **Passage rows** as the left matrix and **Boundary weights** as the right. Predict the shape of **Start and end** and compute the top-left entry.
3. Enumerate answer spans under increasing caps. Compare the original logits with a second example favoring a late endpoint.

[Open the problem set](../notebooks/48_question_answering.ipynb) · [Retrieval-Augmented Generation](../notes/31_rag.md) · [Information Extraction](../notes/49_information_extraction.md)

Further reading · [SQuAD](https://arxiv.org/abs/1606.05250)

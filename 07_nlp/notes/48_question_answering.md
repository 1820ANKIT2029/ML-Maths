# 07.5d · Question Answering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/48_question_answering.md) · [Lecture](../lectures/48_question_answering.md) · [Notebook](../notebooks/48_question_answering.ipynb)

### 1. The Big Picture (What & Why)

**Why can two individually plausible boundaries fail to make an answer?**

Extractive QA locates an answer inside a passage. A start predictor and an end predictor may prefer an impossible ordering. A constrained decoder chooses a valid pair and can compare it with an abstention score.

### 2. How It Works (Intuition & Algorithm)

~~~text
question and passage
   |
   +--> token states
   |
   +--> boundary logits
   |
   +--> valid answer span
~~~

Align annotated answers to token positions. Encode question and passage together, compute boundary scores, discard invalid pairs and convert the winning indices back to original text offsets.

### 3. Visual / Diagram

![question and passage → token states → boundary logits → valid answer span](../diagrams/48_question_answering.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Use **Passage rows** as the left matrix and **Boundary weights** as the right. Predict the shape of **Start and end** and compute the top-left entry.

![Passage rows times Boundary weights gives Start and end](../diagrams/matrix/48_question_answering.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3&0\\0&2\end{bmatrix}=\begin{bmatrix}3&0\\0&2\\3&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3) + (0)(0)=3$. Start scores are 3, 0, 3 and end scores 0, 2, 2. Several spans tie at five. State whether shorter or earlier spans break ties.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Maximum answer length | span search | truncated answers | irrelevant context |

**Strength.** Extracted answers keep source offsets.

**Assumptions and limitations.** Independent endpoints do not model every span interaction. Preserve offsets through tokenization.

**Time and space.** Width-limited search takes $O(TL)$ time and $O(T)$ space with streamed candidates.

### 6. Practical Checks & Companion Notebook

**Experiment.** Enumerate answer spans under increasing caps. Compare the original logits with a second example favoring a late endpoint.

**Sanity check.** The best valid score cannot decrease as the cap grows. Inspect which spans tie for the maximum.

[Open the problem set](../notebooks/48_question_answering.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a larger length cap reduce the best raw score?**

<details>
<summary>Worked answer</summary>

No. The feasible set only expands. Exact match can still fall if a longer incorrect span becomes feasible.

</details>

**Related topics.** [Retrieval-Augmented Generation](../notes/31_rag.md) · [Information Extraction](../notes/49_information_extraction.md)

Further reading · [SQuAD](https://arxiv.org/abs/1606.05250)

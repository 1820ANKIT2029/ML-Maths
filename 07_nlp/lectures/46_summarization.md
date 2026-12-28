# 07.5b · Text Summarization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/46_summarization.md) · [Lecture](../lectures/46_summarization.md) · [Notebook](../notebooks/46_summarization.ipynb)

**Syllabus coverage.** Text Summarization

## 1. How can a summary preserve a rare name while using its own phrasing?

Extractive summarization selects source sentences. Abstractive models generate new text. A pointer-generator can mix vocabulary generation with copying from the source, especially for names or quantities.

![source document → attention over words → copy or generate → short summary](../diagrams/46_summarization.svg)

Identify the facts the summary must preserve. Compare selecting original sentences with generating a shorter version that may copy rare words. Check each retained fact against the source after generation.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $M$ | T by V source word indicators |
| $a$ | T attention probabilities |
| $g$ | V generated probabilities |
| $\lambda$ | generation gate |
| $p$ | final probabilities |
| $c$ | V probabilities in the copy distribution |
| $y$ | index of the desired token |
| $L$ | token log loss |

$$
p=\lambda g+(1-\lambda)M^\top a,\qquad 0\le\lambda\le1\tag{1}
$$

The transpose adds attention assigned to repeated occurrences of the same word. As every row of $M$ sums to one, copied probability also sums to one. For target word $y$ let $c=M^\top a$.

$$
L=-\log p_y,\qquad \frac{\partial L}{\partial\lambda}=\frac{c_y-g_y}{p_y}\tag{2}
$$

If copying assigns greater probability to the desired word, gradient descent reduces the gate. The derivative assumes positive target mass. Factuality still needs checking because copied words can be combined incorrectly.

## 3. A worked example

Use **Copy map** as the left matrix and **Attention** as the right. Predict the shape of **Copy probability** and compute the top-left entry.

![Copy map times Attention gives Copy probability](../diagrams/matrix/46_summarization.svg)

$$
\begin{bmatrix}1&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\1/2\\3/10\end{bmatrix}=\begin{bmatrix}1/2\\1/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/5) + (0)(1/2) + (1)(3/10)=1/2$. The repeated name at positions one and three collects probability 0.5, matching the middle token.

## 4. Can copying produce a word absent from the source?

Its column in $M$ is zero, so its final mass is $\lambda g_y$. At a pure copy gate it cannot be emitted.

### How can a coverage penalty discourage repetition?

Let previous attention mass be $(0.8,0.2)$ and new attention $(0.7,0.3)$. Writing $h$ for previous attention over source positions, the overlap is $\sum_i\min(a_i,h_i)=0.9$. The vector $c$ in the gate derivative instead indexes vocabulary items. Shifting new attention to $(0,1)$ reduces it to 0.2. Such penalties discourage revisiting the same source positions.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Length budget | output size | omitted facts | redundancy |

**Strength.** A copy path handles unusual terms.

**Assumptions and limitations.** Lexical overlap alone misses unsupported relationships. Compare names, numbers and negation against the source.

**Time and space.** A sparse copy distribution needs $O(T+V)$ work and space per generated token.

## 6. Experiment

Mix a source distribution with a generator that underestimates the repeated name. Compute target log loss.

<details>
<summary>Interpret the diagnostic</summary>

The loss for the name increases as generation receives more weight.

</details>

## 7. Problem set

1. Can copying produce a word absent from the source?
2. Use **Copy map** as the left matrix and **Attention** as the right. Predict the shape of **Copy probability** and compute the top-left entry.
3. Mix a source distribution with a generator that underestimates the repeated name. Compute target log loss.

[Open the problem set](../notebooks/46_summarization.ipynb) · [Hallucination Detection and Mitigation](../notes/34_hallucination.md) · [Prompt Compression](../notes/42_prompt_compression.md)

Further reading · [Pointer-Generator Networks](https://arxiv.org/abs/1704.04368)

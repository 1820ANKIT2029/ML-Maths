# 08.1o · Visual Question Answering

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/15_visual_question_answering.md) · [Lecture](../lectures/15_visual_question_answering.md) · [Notebook](../notebooks/15_visual_question_answering.ipynb)

### 1. The Big Picture (What & Why)

**Why should “what color?” and “how many?” use different parts of an image?**

Visual question answering (VQA) combines a question and an image to predict an answer. The question can direct attention to particular regions, but plausible answers may also come from language shortcuts.

### 2. How It Works (Intuition & Algorithm)

~~~text
encode regions
   |
   +--> encode question
   |
   +--> attend to evidence
   |
   +--> predict answer
~~~

Encode visual regions and the question in comparable coordinates. Give greater weight to relevant regions and combine the result with the question before predicting an answer.

### 3. Visual / Diagram

![What color is the disk? → Localize the relevant cue → Read the visual evidence](../diagrams/15_visual_question_answering.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $F$ | n image regions by d features |
| $q$ | d question vector |
| $a$ | n attention weights |
| $h$ | d visual summary |
| $W$ | 2d by K answer head |
| $y$ | answer distribution |
| $p,s$ | answer probabilities and region scores |
| $L,g$ | answer loss and derivative with respect to the visual summary |

$$
a=\operatorname{softmax}(Fq/\sqrt d),\qquad h=F^\top a,\quad p=\operatorname{softmax}(W^\top[h;q])\tag{1}
$$

For a fixed question, a normalized weighted sum emphasizes relevant regions. Fit answer distribution $y$ using $L=-y^\top\log p$. With $g=\nabla_h L$, differentiating $h=F^\top a$ gives $\nabla_a L=Fg$. Since $\partial a_i/\partial s_j=a_i(\mathbf1[i=j]-a_j)$, multiplying by the transposed softmax Jacobian gives the score gradient.

$$
\nabla_s L=(\operatorname{diag}(a)-aa^\top)Fg,\qquad s=Fq/\sqrt d\tag{2}
$$

Only relative region scores matter. Test with the same question on different images and with a question-only baseline. A weighted mean by itself can hide repeated identical objects and make counting difficult.

#### Worked example

Use **Region transpose** as the left matrix and **Question attention** as the right. Predict the shape of **Visual summary** and compute the top-left entry.

![Region transpose times Question attention gives Visual summary](../diagrams/matrix/15_visual_question_answering.svg)

$$
\begin{bmatrix}1&0&0\\0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3/5\\3/10\\1/10\end{bmatrix}=\begin{bmatrix}3/5\\2/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3/5) + (0)(3/10) + (0)(1/10)=3/5$. These supplied weights illustrate the weighted sum. The second and third region vectors are identical, so the dot-product rule above must give them equal weights. Taking $q=(\sqrt2\log 3,0)^\top$ produces scores $(\log 3,0,0)$ and weights $(0.6,0.2,0.2)$, giving the same summary $(0.6,0.4)^\top$. Changing the question can redistribute mass even with the same image regions.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Region count | evidence granularity | objects merged | distractors added |

**Strength.** Reasoning can depend on localized visual cues.

**Assumptions and limitations.** Attention scores alone do not establish causality. Use counterfactual image pairs.

**Time and space.** One question-to-region attention pass takes $O(nd)$ work and stores $O(nd)$ region features.

### 6. Practical Checks & Companion Notebook

**Experiment.** Sweep a question between two cue directions and plot how much mass the visual summary places on each cue.

**Sanity check.** With equal query scores each of three regions gets one third. The repeated second cue then receives two thirds.

[Open the problem set](../notebooks/15_visual_question_answering.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why can a question-only baseline appear strong?**

<details>
<summary>Worked answer</summary>

If 80 of 100 examples have answer “yes”, always predicting yes gives 80 percent accuracy. Balancing answers or pairing opposite images exposes the shortcut.

</details>

**Related topics.** [Image–Text Retrieval](../notes/16_image_text_retrieval.md) · [Multimodal Vision–Language Models](../notes/25_vision_language_models.md)

Further reading · [VQA](https://arxiv.org/abs/1505.00468)

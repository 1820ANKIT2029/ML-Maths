# 07.2i · ELMo

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/17_elmo.md) · [Lecture](../lectures/17_elmo.md) · [Notebook](../notebooks/17_elmo.ipynb)

### 1. The Big Picture (What & Why)

**Why might a syntax task prefer a different layer from a meaning task?**

ELMo builds a contextual vector from a bidirectional language model. A downstream task learns how much to use each layer, so the same pretrained model can supply different representations.

### 2. How It Works (Intuition & Algorithm)

~~~text
character encoder
   |
   +--> two directional LMs
   |
   +--> layer stack
   |
   +--> task mixture
~~~

Encode each token from its characters and sentence context. Collect the states from several depths, choose one shared mixture for the task and scale the resulting features.

### 3. Visual / Diagram

![character encoder → two directional LMs → layer stack → task mixture](../diagrams/17_elmo.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $H_l$ | T by d states at layer l |
| $a$ | L trainable layer logits |
| $s$ | layer weights |
| $\gamma$ | learned scale |
| $Y$ | mixed token rows |
| $T,d,L$ | number of tokens, hidden width and number of aligned layers |

$$
s=\operatorname{softmax}(a),\qquad Y=\gamma\sum_{l=1}^L s_l H_l\tag{1}
$$

The forward language model predicts from a left prefix and the backward model from a right suffix. Concatenate their states at each position. Align layer widths, then differentiate the weighted sum using the softmax derivative.

$$
\frac{\partial Y}{\partial a_j}=\gamma s_j\left(H_j-\sum_l s_lH_l\right)\tag{2}
$$

Substituting $\partial s_l/\partial a_j=s_l(\mathbf1[l=j]-s_j)$ into $\gamma\sum_l H_l\,\partial s_l/\partial a_j$ yields the displayed derivative. Increasing one logit moves the unscaled mixture toward its layer. If all layers coincide the task cannot learn a preference from the mixed representation alone.

#### Worked example

Use **Layer weights** as the left matrix and **Layer vectors** as the right. Predict the shape of **Token vector** and compute the top-left entry.

![Layer weights times Layer vectors gives Token vector](../diagrams/matrix/17_elmo.svg)

$$
\begin{bmatrix}1/4&3/4\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&2\end{bmatrix}=\begin{bmatrix}1/2&3/2\end{bmatrix}\tag{3}
$$

The first entry is $(1/4)(2) + (3/4)(0)=1/2$. For scale one the second feature is 1.5. Each row of the right-hand matrix represents a different layer for the same token.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Layer dropout | reliance on a single layer | fragile weighting | noisy features |

**Strength.** Only a few mixture parameters are needed.

**Assumptions and limitations.** Bidirectional features require the full sentence. Avoid future context in forecasting.

**Time and space.** Mixing cached states takes $O(LTd)$ time and space for the cache.

### 6. Practical Checks & Companion Notebook

**Experiment.** Sweep the second layer logit and check its derivative against a centered finite difference.

**Sanity check.** The slope peaks at equal weights and approaches zero when one layer dominates.

[Open the problem set](../notebooks/17_elmo.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Which parameters are redundant?**

<details>
<summary>Worked answer</summary>

Adding a common constant to every layer logit cancels during normalization. A fixed mixture is therefore represented by infinitely many logit vectors.

</details>

**Related topics.** [BERT-Based Contextual Embeddings](../notes/18_contextual_embeddings.md) · [Prompt Tuning](../notes/26_prompt_tuning.md)

Further reading · [Deep Contextualized Word Representations](https://arxiv.org/abs/1802.05365)

# 08.2c · Contrastive Vision

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/20_contrastive_vision.md) · [Lecture](../lectures/20_contrastive_vision.md) · [Notebook](../notebooks/20_contrastive_vision.ipynb)

**Syllabus coverage.** Contrastive Vision (CLIP, ALIGN, SigLIP)

## 1. How does a batch of paired images and text create its own negatives?

Contrastive vision training pulls matching image and sentence vectors together. It can use other pairs in the same batch as competing explanations. This makes category names useful search queries.

![Matched pairs on diagonal → Sharpen the distribution → Score a row and a column](../diagrams/20_contrastive_vision.svg)

Build a batch whose row indices identify matching images and texts. Compute scores in both retrieval directions. Bring true pairs closer and inspect alternative captions that the loss treats as negatives.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $U,V$ | n by d unit image and text vectors |
| $\tau$ | positive temperature |
| $S$ | n by n logits |
| $P,Q$ | row probabilities on S and its transpose |
| $I$ | identity target |
| $L$ | symmetric image-to-text and text-to-image loss |
| $y_{ij},b$ | signed match label and offset for the sigmoid alternative |

$$
S=UV^\top/\tau,\quad P=\operatorname{softmax}_{\rm row}(S),\quad Q=\operatorname{softmax}_{\rm row}(S^\top)\tag{1}
$$

CLIP pairs row and column objectives. A row selects the correct text, a column selects the correct image. ALIGN also learns dual encoders with contrastive training, emphasizing scale with noisy image–text pairs. The row loss at $i$ is $-S_{ii}+\log\sum_j e^{S_{ij}}$, giving score derivatives $P_{ij}-\mathbf1[i=j]$. The column loss at $j$ gives $Q_{ji}-\mathbf1[i=j]$ at the same entry. Sum the two contributions and divide by $2n$.

$$
L=-\frac1{2n}\sum_i(\log P_{ii}+\log Q_{ii}),\qquad \nabla_S L=\frac{P+Q^\top-2I}{2n}\tag{2}
$$

SigLIP instead classifies each pair with a sigmoid. For signed match label $y_{ij}\in\{-1,1\}$ and logit bias $b$, one term is $\log(1+\exp(-y_{ij}(S_{ij}+b)))$. Pairwise scoring removes the need for a shared row normalizer. Duplicate positives still require care.

## 3. A worked example

Use **Image embeddings** as the left matrix and **Text transpose** as the right. Predict the shape of **Cosine scores** and compute the top-left entry.

![Image embeddings times Text transpose gives Cosine scores](../diagrams/matrix/20_contrastive_vision.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5&3/5\\3/5&4/5\end{bmatrix}=\begin{bmatrix}4/5&3/5\\3/5&4/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(4/5) + (0)(3/5)=4/5$. The diagonal margin is 0.2. At temperature 0.1 the odds of the correct text are $e^2$ to one. Both directions agree for this symmetric pair.

## 4. Does adding the same constant to every logit change the loss?

A global constant cancels in both CLIP normalizers. In a sigmoid pair objective the logit offset changes every positive probability and matters for class balance.

### What happens if a caption is repeated?

Two identical text vectors have equal scores for every image. If exactly one is assigned as the correct column, its row probability is at most $1/2$. The minimum row loss is therefore at least $\log2$. A multiple-positive loss can credit both columns.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | hardness of competition | noisy pairs dominate | weak discrimination |

**Strength.** The same embeddings support retrieval and label prompts.

**Assumptions and limitations.** A mismatched caption or false negative can distort training. Audit duplicates.

**Time and space.** All pairs take $O(n^2d)$ work and an explicit matrix takes $O(n^2)$ space.

## 6. Experiment

Hold the batch fixed and sweep a common offset for contrastive softmax and pairwise logistic losses.

<details>
<summary>Interpret the diagnostic</summary>

The softmax curve is horizontal. Logistic loss rises as the offset makes all pairs positive or all negative.

</details>

## 7. Problem set

1. Does adding the same constant to every logit change the loss?
2. Use **Image embeddings** as the left matrix and **Text transpose** as the right. Predict the shape of **Cosine scores** and compute the top-left entry.
3. Hold the batch fixed and sweep a common offset for contrastive softmax and pairwise logistic losses.

[Open the problem set](../notebooks/20_contrastive_vision.ipynb) · [Image–Text Retrieval](../notes/16_image_text_retrieval.md) · [Multimodal Vision–Language Models](../notes/25_vision_language_models.md)

Further reading · [CLIP](https://arxiv.org/abs/2103.00020) · [ALIGN](https://arxiv.org/abs/2102.05918) · [SigLIP](https://arxiv.org/abs/2303.15343)

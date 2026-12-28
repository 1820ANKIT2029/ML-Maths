# 08.2b · Vision Transformers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/19_vision_transformers.md) · [Lecture](../lectures/19_vision_transformers.md) · [Notebook](../notebooks/19_vision_transformers.ipynb)

**Syllabus coverage.** Vision Transformers (ViT, Swin, DeiT, BEiT, DINOv2)

## 1. What allows two distant image patches to exchange information in one layer?

A Vision Transformer (ViT) embeds patches as tokens and mixes them by attention. A patch showing a wheel can immediately read evidence from a distant patch showing handlebars.

![Image patches → Global token mixing → Shifted local windows](../diagrams/19_vision_transformers.svg)

Tile the image in a fixed order, flatten each tile and learn a projection. Add positions, exchange information between patches and use the resulting rows for classification or dense prediction.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | N flattened patches by patch width |
| $E$ | learned projection to d channels |
| $P$ | N by d position embeddings |
| $Q,K$ | N by h query and key rows |
| $V$ | N value rows |
| $H$ | N by d input tokens |
| $W_Q,W_K,W_V$ | query, key and value projections |
| $A,Y$ | N by N attention weights and mixed token rows |

$$
H=XE+P,\qquad [Q,K,V]=H[W_Q,W_K,W_V]\tag{1}
$$

The three projection matrices create queries, keys and values. Each dot product estimates a match. With all query and key entries independent, centered and of unit variance, each product $q_i k_i$ has mean zero and second moment $E[q_i^2]E[k_i^2]=1$. Variances add across coordinates, so $\operatorname{Var}(q^\top k)=h$ and dividing by $\sqrt h$ gives unit variance. Rescale before comparing keys in a row.

$$
A=\operatorname{softmax}_{\rm row}(QK^\top/\sqrt h),\qquad Y=AV\tag{2}
$$

ViT uses global mixing. Swin alternates window partitions and shifts them to connect adjacent windows. DeiT introduces teacher supervision through a distillation token. BEiT predicts discrete targets for hidden patches. DINOv2 uses self-supervised image and patch objectives with curated data. These training signals can share an attention backbone.

## 3. A worked example

Use **Patch rows** as the left matrix and **Projection** as the right. Predict the shape of **Token rows** and compute the top-left entry.

![Patch rows times Projection gives Token rows](../diagrams/matrix/19_vision_transformers.svg)

$$
\begin{bmatrix}1&0&0&1\\0&1&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\0&1\\1&0\end{bmatrix}=\begin{bmatrix}2&0\\0&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0) + (0)(0) + (1)(1)=2$. Both patches have average brightness one half. Their embeddings $(2,0)$ and $(0,2)$ distinguish the two diagonals. Add positional information before global attention.

## 4. How does doubling patch side affect attention?

An evenly tiled image has one quarter as many tokens. Squaring the token count yields one sixteenth as many global score entries, ignoring special tokens.

### How can shifting windows connect previously isolated rows?

On a line of eight tokens use windows 1–4 and 5–8. After local mixing, tokens three and six each summarize their own group. A shifted window covering 3–6 can now combine both summaries. Mask wraparound so opposite image edges are not treated as neighbors.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Patch side | spatial granularity | many attention pairs | small structures lost |

**Strength.** Global content matching has short paths.

**Assumptions and limitations.** Without position cues attention alone cannot identify absolute location. Include padding and special tokens when counting memory.

**Time and space.** Global mixing uses $O(N^2h)$ work and $O(N^2)$ scores at value width $h$. For $N/m$ full windows of $m$ tokens each, the score count is $(N/m)m^2=Nm$.

## 6. Experiment

Compare global attention and fixed local windows on a 224 by 224 image across patch sizes.

<details>
<summary>Interpret the diagnostic</summary>

At patch side 16 there are 196 tokens before any class token. Local scores equal 196 times 49 when windows are seven patches wide.

</details>

## 7. Problem set

1. How does doubling patch side affect attention?
2. Use **Patch rows** as the left matrix and **Projection** as the right. Predict the shape of **Token rows** and compute the top-left entry.
3. Compare global attention and fixed local windows on a 224 by 224 image across patch sizes.

[Open the problem set](../notebooks/19_vision_transformers.ipynb) · [CNN-Based Models](../notes/18_cnn_models.md) · [Self-Supervised Vision](../notes/21_self_supervised_vision.md)

Further reading · [ViT](https://arxiv.org/abs/2010.11929) · [Swin Transformer](https://arxiv.org/abs/2103.14030) · [DeiT](https://arxiv.org/abs/2012.12877) · [BEiT](https://arxiv.org/abs/2106.08254) · [DINOv2](https://arxiv.org/abs/2304.07193)

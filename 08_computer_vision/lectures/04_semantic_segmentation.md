# 08.1d · Semantic Segmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/04_semantic_segmentation.md) · [Lecture](../lectures/04_semantic_segmentation.md) · [Notebook](../notebooks/04_semantic_segmentation.ipynb)

**Syllabus coverage.** Semantic Segmentation

## 1. Which category occupies each pixel?

Semantic segmentation predicts a class map at image resolution. Adjacent cars share the same car label. The model needs to recognize the category and place its boundary accurately.

![Original scene → One class per pixel → Grid of class indices](../diagrams/04_semantic_segmentation.svg)

Predict a category distribution at each location. Restore scores to the annotation grid, compare labeled positions and reshape the class decisions into a mask.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $F$ | S coarse locations by d features |
| $W$ | d by K classifier |
| $U$ | N by S upsampling matrix |
| $Y$ | N by K pixel targets |
| $m$ | valid-pixel indicators |
| $P$ | pixel probabilities |
| $Z$ | N by K upsampled logits |
| $L$ | cross entropy averaged over valid pixels |
| $TP,FP,FN$ | correct, spurious and missed positive pixels for one class |

$$
Z=UFW,\quad P=\operatorname{softmax}_{\rm row}(Z),\qquad L=-\frac{\langle Y,\operatorname{diag}(m)\log P\rangle_F}{\mathbf1^\top m}\tag{1}
$$

Flatten each spatial grid in the same order. Put $M=\sum_i m_i>0$. For one-hot targets the per-pixel loss is $m_i(\log\sum_k e^{Z_{ik}}-\sum_k Y_{ik}Z_{ik})/M$. Thus $\nabla_Z L=\operatorname{diag}(m)(P-Y)/M$. With $Z=(UF)W$, each weight gradient is a sum of logit gradients times the corresponding entry of $UF$. A source cell may supply several output pixels, so its derivative sums their weighted errors through the transpose of the upsampler.

$$
\nabla_W L=F^\top U^\top\operatorname{diag}(m)(P-Y)/(\mathbf1^\top m)\tag{2}
$$

Require a positive number of labeled pixels. At inference reshape the winning class indices to the image grid. For each class compute $TP/(TP+FP+FN)$ and average over the declared class set to obtain mean IoU. If a class has zero union, the ratio is undefined. Follow the benchmark convention, for example omitting that class and reporting the number included.

## 3. A worked example

Use **Upsampling** as the left matrix and **Coarse logits** as the right. Predict the shape of **Pixel logits** and compute the top-left entry.

![Upsampling times Coarse logits gives Pixel logits](../diagrams/matrix/04_semantic_segmentation.svg)

$$
\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&-1\\-1&2\end{bmatrix}=\begin{bmatrix}2&-1\\2&-1\\-1&2\\-1&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1)=2$. Duplicating each coarse row yields two pixels of class one followed by two of class two. No classifier acting only on these duplicated rows can distinguish pixels inside a pair.

## 4. Why use nearest-neighbor resizing for class IDs?

Averaging integer IDs zero and two gives one, which may denote a completely different object. Interpolate continuous scores or transform labels with a discrete rule.

### How does a void pixel affect a gradient?

Suppose the first two output rows share a coarse cell. Their raw class errors are $(0.2,-0.2)$ and $(-0.5,0.5)$. If the second row is void, the contribution before normalization is only $(0.2,-0.2)$. Counting the void row in the denominator would still shrink the gradient incorrectly.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Output stride | coarse spacing | high memory | lost boundaries |

**Strength.** Dense labels preserve scene layout.

**Assumptions and limitations.** A dominant background inflates accuracy. Ignore void labels consistently in loss and metrics.

**Time and space.** The head takes $O(SdK)$ plus $O(NK)$ for fixed-size interpolation and stores $O(NK)$ dense scores.

## 6. Experiment

Shift a thin road mask inside a large background. Compare overall pixel accuracy with foreground IoU.

<details>
<summary>Interpret the diagnostic</summary>

After a full road-width shift the foreground overlap is zero even though most pixels remain correct.

</details>

## 7. Problem set

1. Why use nearest-neighbor resizing for class IDs?
2. Use **Upsampling** as the left matrix and **Coarse logits** as the right. Predict the shape of **Pixel logits** and compute the top-left entry.
3. Shift a thin road mask inside a large background. Compare overall pixel accuracy with foreground IoU.

[Open the problem set](../notebooks/04_semantic_segmentation.ipynb) · [Instance Segmentation](../notes/05_instance_segmentation.md) · [Panoptic Segmentation](../notes/06_panoptic_segmentation.md)

Further reading · [U-Net](https://arxiv.org/abs/1505.04597)

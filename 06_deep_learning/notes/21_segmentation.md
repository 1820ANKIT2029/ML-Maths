# 06.2k · Image Segmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/21_segmentation.md) · [Full lecture](../lectures/21_segmentation.md) · [Problem set](../notebooks/21_segmentation.ipynb)

### 1. The Big Picture (What & Why)

**Why do accurate object labels still produce blurry boundaries?**

An encoder can recognize a road while losing the exact curb position after repeated pooling.

Segmentation assigns labels to pixels. A decoder combines semantic features with spatial detail to recover boundaries.

### 2. How It Works (Intuition & Algorithm)

Resize a coarse feature map to the grid of a finer one. Concatenate their features and turn each aligned row into a class distribution.

~~~text
encode image
   |
   +--> upsample context
   |
   +--> join skip features
   |
   +--> pixel logits
~~~

### 3. Visual / Diagram

![encode image → upsample context → join skip features → pixel logits](../diagrams/21_segmentation.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $U$ | fixed upsampling operator |
| $H$ | coarse features |
| $S$ | aligned skip features |
| $W$ | classifier |
| $Y$ | pixel targets |
| $Z,P$ | pixel logits and probabilities |
| $N$ | number of labeled rows |

$$
Z=[UH,S]W,\qquad P=\operatorname{softmax}_{\rm row}(Z)\tag{1}
$$

Flatten pixels into rows. A fully convolutional network makes dense predictions. U-Net concatenates high-resolution features with upsampled ones. Class probabilities $P$ compete within each pixel.

$$
L=-\frac1N\sum_{i,c}m_iY_{ic}\log P_{ic},\qquad \nabla_Z L=\operatorname{diag}(m)(P-Y)/N\tag{2}
$$

Use $m_i=1$ for a labeled row and zero otherwise, with $N=\sum_i m_i>0$. Use zero target rows for ignored pixels. For labeled rows $\sum_c Y_{ic}=1$, so the loss contribution is $(\log\sum_c e^{Z_{ic}}-\sum_c Y_{ic}Z_{ic})/N$. Differentiation gives $(P_{ic}-Y_{ic})/N$ there and zero on ignored rows. Skip the loss if every row is ignored. Semantic masks identify classes. Instance masks also separate adjacent objects of the same class.

**Key assumptions.** Upsampled and skip features must refer to the same pixel grid. Crop or align them before fusion and exclude ignored labels from the metric.

#### What restores fine detail?

**FCN** predicts spatial class scores and upsamples them. **U-Net** concatenates aligned high-resolution encoder features with decoder features. **PSPNet** pools at several spatial scales, upsamples the pooled maps and concatenates them for context. **Mask R-CNN** predicts a separate mask for each region using aligned samples, which lets two adjacent people have distinct masks.

**DeepLab v1** uses atrous filters and boundary refinement with a conditional random field. **v2** adds parallel dilation rates in atrous spatial pyramid pooling. **v3** revises this module with image-level context and normalization. **[v3+](https://arxiv.org/abs/1802.02611)** adds a decoder to sharpen boundaries. A three-tap filter at dilation $r$ spans $2r+1$ sites while sampling only three.

#### Worked example

Find entry $(1,1)$ of **Fine scores** by pairing the first row of **Upsampling** with the first column of **Coarse scores**. Predict the output shape first.

![Upsampling times Coarse scores gives Fine scores.](../diagrams/matrix/21_segmentation.svg)

$$
\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}1\\1\\0\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. Duplicating coarse scores gives $(1,1,0,0)$. A high-resolution skip can shift a boundary within a duplicated pair.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Output stride | coarse map spacing | large feature memory | lost boundaries |

**Strength.** Produces detailed spatial predictions.

**Limitation.** Spatial misalignment can silently shift masks.

**Time and space.** For $M$ total pixels including ignored ones, $d$ joined features and $k$ classes the dense classifier costs $O(Mdk)$ time and $O(Mk)$ score storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare an upsampled-only decoder with a skip-assisted one on a four-pixel edge.

**Sanity check.** This is a representability test on one edge. A least-squares fit here does not measure segmentation accuracy on new images.

[Open the problem set](../notebooks/21_segmentation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Can the decoder uniquely invert average pooling?

<details>
<summary>Worked argument</summary>

The pairs $(1,0)$ and $(0,1)$ have the same mean. Any deterministic decoder given only that mean produces the same answer for both. Skip features can preserve the missing distinction.

</details>

**Related topics.** [Vision Losses](../notes/15_vision_losses.md) · [Object Detection](../notes/20_detection.md)

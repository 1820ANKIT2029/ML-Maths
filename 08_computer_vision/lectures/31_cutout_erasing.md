# 08.3c · Cutout and Random Erasing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/31_cutout_erasing.md) · [Lecture](../lectures/31_cutout_erasing.md) · [Notebook](../notebooks/31_cutout_erasing.ipynb)

**Syllabus coverage.** Cutout / Random Erasing

## 1. How can covering part of an image discourage reliance on one visual shortcut?

Cutout hides a region during training. Random Erasing also samples the region shape and fill. If enough evidence remains, the classifier can learn to use more than one distinctive patch.

![Original evidence → Cover a contiguous region → Visible evidence](../diagrams/31_cutout_erasing.svg)

Choose a rectangle inside a training image, replace its contents and decide whether the remaining object still justifies the original target. Compare model performance across occlusion sizes and locations.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | N by c pixel rows |
| $m$ | N binary keep indicators |
| $D$ | diagonal keep operator |
| $F$ | N by c fill values |
| $G$ | gradient in transformed image |
| $X'$ | image after erasing |
| $r$ | fraction of erased pixels |

$$
D=\operatorname{diag}(m),\qquad X'=DX+(I-D)F\tag{1}
$$

Use one spatial mask across channels. For a fixed fill independent of the image, only retained pixels influence the output. Transpose the linear part to propagate a loss derivative. The erased fraction equals the share of zero entries.

$$
\nabla_X L=D^\top G,\qquad r=1-\mathbf1^\top m/N\tag{2}
$$

This describes a fixed sampled mask. Neighboring pixels have correlated erasure events inside a rectangle. The operation usually keeps the classification target, unlike combining two labeled images. Decide separately whether hidden annotations in a dense task should be ignored.

## 3. A worked example

Use **Keep mask** as the left matrix and **Pixels** as the right. Predict the shape of **Zero-filled pixels** and compute the top-left entry.

![Keep mask times Pixels gives Zero-filled pixels](../diagrams/matrix/31_cutout_erasing.svg)

$$
\begin{bmatrix}1&0&0&0\\0&0&0&0\\0&0&0&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\3\\2\\4\end{bmatrix}=\begin{bmatrix}1\\0\\0\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(3) + (0)(2) + (0)(4)=1$. Two of four positions remain. The derivative in the middle two source positions vanishes when the fill is constant. Their label still contributes to a classification loss through visible features.

## 4. Does area fraction equal the probability of hiding the object?

No. A small central rectangle can hide an entire small central object. The same area at a corner can leave it untouched. Location and target size matter.

### Does erasing have the same effect as dropout?

With zero fill and uniform keep probability $q>0$, a fixed input $x$ gives expected output $E[mx]=qx$. Conditional on keeping it, the value is $x$. Inverted dropout rescales by $1/q$ to preserve its expectation. A contiguous erasing region also creates spatial dependence among nearby pixels.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Erased fraction | occlusion severity | shortcut retained | object removed |

**Strength.** Contiguous occlusion models missing parts.

**Assumptions and limitations.** Large masks can erase all class evidence. Measure overlap with the object as well as mask area.

**Time and space.** Mask application takes $O(Nc)$ work and $O(N)$ mask memory when expanded.

## 6. Experiment

Move a fixed eraser across a small synthetic object and compare erased image area with lost object fraction.

<details>
<summary>Interpret the diagnostic</summary>

Mask area stays constant even when the object becomes completely invisible.

</details>

## 7. Problem set

1. Does area fraction equal the probability of hiding the object?
2. Use **Keep mask** as the left matrix and **Pixels** as the right. Predict the shape of **Zero-filled pixels** and compute the top-left entry.
3. Move a fixed eraser across a small synthetic object and compare erased image area with lost object fraction.

[Open the problem set](../notebooks/31_cutout_erasing.ipynb) · [Mixup and CutMix](../notes/32_mixup_cutmix.md) · [Copy-Paste Augmentation](../notes/36_copy_paste.md)

Further reading · [Cutout](https://arxiv.org/abs/1708.04552) · [Random Erasing](https://arxiv.org/abs/1708.04896)

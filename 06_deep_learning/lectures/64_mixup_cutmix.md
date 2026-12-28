# 06.9f · Mixup and CutMix

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/64_mixup_cutmix.md) · [Full lecture](../lectures/64_mixup_cutmix.md) · [Problem set](../notebooks/64_mixup_cutmix.ipynb)

**Syllabus coverage.** Mixup / CutMix

## 1. How should the label change if two images contribute to one input?

A picture contains most of one scene and a pasted rectangle from another. Keeping only the first label discards evidence from the patch.

Mixup forms convex combinations of examples. CutMix replaces a spatial region and mixes targets using its realized area.

![pair samples → blend or replace → mix labels → weighted loss](../diagrams/64_mixup_cutmix.svg)

## 2. Mathematical formulation

Pair examples by a permutation. Either interpolate all pixels or splice a region, then mix targets according to the actual contribution of each source.

| Symbol | Meaning and shape |
|---|---|
| $P$ | row permutation |
| $X,Y$ | training inputs and targets |
| $\lambda$ | first image fraction |
| $M$ | binary spatial keep mask |
| $A$ | batch mixing matrix |
| $H,W$ | image height and width |

$$
A=\lambda I+(1-\lambda)P,\quad \widetilde X=AX,\quad \widetilde Y=AY\tag{1}
$$

Mixup uses the same coefficients for input and label rows. For CutMix apply a mask shared across channels. Compute the fraction after clipping any rectangle at the image boundary.

$$
\widetilde X=M\odot X+(1-M)\odot PX,\qquad\lambda=\frac{\sum_{ij}M_{ij}}{HW}\tag{2}
$$

Here $H,W$ are image dimensions. Use $AY$ for targets when the same mask area applies to every pair. At a fixed prediction $p$, expanding $-(\lambda y_a+(1-\lambda)y_b)^\top\log p$ gives $\lambda\,\mathrm{CE}(y_a,p)+(1-\lambda)\,\mathrm{CE}(y_b,p)$. Differentiating both sides gives identical gradients when both losses use that same mixed input.

**Key assumptions.** The interpolation assumes labels admit a meaningful weighted target. For CutMix use visible area after boundary clipping.

## 3. A worked example

Find entry $(1,1)$ of **Targets** by pairing the first row of **Mixing matrix** with the first column of **One-hot labels**. Predict the output shape first.

![Mixing matrix times One-hot labels gives Targets.](../diagrams/matrix/64_mixup_cutmix.svg)

$$
\begin{bmatrix}3/4&1/4\\1/4&3/4\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}3/4&1/4\\1/4&3/4\end{bmatrix}\tag{3}
$$

The first entry is $(3/4)(1) + (1/4)(0)=3/4$. Both rows still sum to one. A patch covering a quarter of the image gives the same label weights even though its pixels are copied as a block.

## 4. Are Mixup and CutMix predictions required to coincide at identical weights?

No. The label coefficients match, but the inputs differ. A convolution can respond strongly to a patch edge that does not appear in a global interpolation. Even the semantics of area weighting are approximate.

### What changes when the patch crosses an image boundary?

In an $8\times8$ image a requested $4\times4$ replacement extends two columns outside the image. Only eight pixels come from the donor.

$$
\lambda=1-\frac{4\cdot2}{8\cdot8}=\frac78,\qquad \tilde y=\tfrac78 y_a+\tfrac18 y_b.\tag{4}
$$

Using the requested area would double the donor label mass. Geometric area remains a proxy for how much semantic evidence the patch contains.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Beta concentration | mixing ratio distribution | near-original samples | frequent equal blends |

**Strength.** Introduces soft supervision between examples.

**Limitation.** Area need not equal semantic contribution.

**Time and space.** Both methods take $O(nHWC)$ pixel work during training. Inference is unchanged.

## 6. Experiment

Construct paired four-by-four images and compare blending with patch replacement at the same area fraction. Verify the cross-entropy identity.

<details>
<summary>Interpret the result</summary>

Equal global means can coexist with different local contrast. Plot the center row to see the difference.

</details>

## 7. Problem set

1. Are Mixup and CutMix predictions required to coincide at identical weights?
2. Find entry $(1,1)$ of **Targets** by pairing the first row of **Mixing matrix** with the first column of **One-hot labels**. Predict the output shape first.
3. Construct paired four-by-four images and compare blending with patch replacement at the same area fraction. Verify the cross-entropy identity.

[Work through the calculations](../notebooks/64_mixup_cutmix.ipynb) · [Data Augmentation](../notes/61_augmentation.md) · [Label Smoothing](../notes/63_label_smoothing.md)

Further reading · [Research paper · arXiv 1905.04899](https://arxiv.org/abs/1905.04899)

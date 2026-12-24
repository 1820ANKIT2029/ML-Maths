# 06.9c · Data Augmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/61_augmentation.md) · [Full lecture](../lectures/61_augmentation.md) · [Problem set](../notebooks/61_augmentation.ipynb)

**Syllabus coverage.** Data Augmentation

## 1. When is a transformed training example still correctly labeled?

Rotating a picture of a cup may preserve its identity. Rotating a handwritten 6 can change the intended label.

Data augmentation trains on transformed examples to encourage a chosen invariance or a corresponding transformation of outputs.

![split original cases → sample transform → adjust target → train on views](../diagrams/61_augmentation.svg)

## 2. Mathematical formulation

Split original examples first. For each training view, transform its labels consistently with the geometry and keep related views together.

| Symbol | Meaning and shape |
|---|---|
| $x_i,y_i$ | input and target |
| $T$ | random transformation |
| $S_T$ | target transformation |
| $f$ | predictor |
| $P$ | spatial permutation shared by input and dense label rows |
| $\ell$ | per-example loss |

$$
L=\frac1n\sum_i E_T[\ell(f(Tx_i),S_T y_i)]\tag{1}
$$

For invariant classification $S_T$ is the identity. For segmentation apply the same geometric transform to the mask. Split related originals first so that transformed siblings stay in one partition.

$$
X'=PX,\quad Y'=PY,\quad P^\top P=I\tag{2}
$$

A pixel permutation $P$ applied to both image and mask preserves their alignment. Orthogonality preserves Euclidean distances. Interpolated rotations are more complicated and categorical masks require suitable resampling.

**Key assumptions.** A transformed example must still have a valid target. Choose transformations that preserve the task or transform the annotation with the input.

## 3. A worked example

Find entry $(1,1)$ of **Aligned flip** by pairing the first row of **Flip** with the first column of **Pixel and mask**. Predict the output shape first.

![Flip times Pixel and mask gives Aligned flip.](../diagrams/matrix/61_augmentation.svg)

$$
\begin{bmatrix}0&0&1\\0&1&0\\1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2&1\\4&0\\8&0\end{bmatrix}=\begin{bmatrix}8&0\\4&0\\2&1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(2) + (0)(4) + (1)(8)=8$. The positive mask follows pixel 2 to the last position. Flipping just the input would teach an inconsistent localization rule.

## 4. Why do many views not create independent test examples?

All views share their original object's identity and nuisance factors. Sampling across views can leak that identity. Estimate uncertainty across independent source objects instead.

### When does flipping an image change its target?

Use zero-based pixel coordinates on width $W$. A horizontal reflection sends $x$ to $W-1-x$. Apply it to both inclusive box endpoints, then reorder them.

$$
[x_l,x_r]\mapsto[W-1-x_r,W-1-x_l].\tag{4}
$$

With width 10, the box $[1,3]$ becomes $[6,8]$. Its width remains three pixels. Applying the transform twice must return the original annotation.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Transform magnitude | variation introduced | little invariance | semantic damage |

**Strength.** Training can encode domain knowledge.

**Limitation.** Incorrect transformations produce systematic label noise.

**Time and space.** A pixelwise transform costs $O(HWC)$ per image. On-the-fly sampling avoids storing copies.

## 6. Experiment

Train a classifier on synthetic left-right features where the target is symmetric. Compare validation scores on swapped inputs with and without training-only flips.

<details>
<summary>Interpret the result</summary>

The synthetic training set places signal mainly on one side. The label rule is unchanged under swapping.

</details>

## 7. Problem set

1. Why do many views not create independent test examples?
2. Find entry $(1,1)$ of **Aligned flip** by pairing the first row of **Flip** with the first column of **Pixel and mask**. Predict the output shape first.
3. Train a classifier on synthetic left-right features where the target is symmetric. Compare validation scores on swapped inputs with and without training-only flips.

[Work through the calculations](../notebooks/61_augmentation.ipynb) · [Mixup and CutMix](../notes/64_mixup_cutmix.md) · [Early Stopping](../notes/60_early_stopping.md)

Further reading · [Research paper · arXiv 1805.09501](https://arxiv.org/abs/1805.09501)

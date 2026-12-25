# 12.5e · Image Preprocessing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/12_image_preprocessing.md) · [Lecture](../lectures/12_image_preprocessing.md) · [Notebook](../notebooks/12_image_preprocessing.ipynb)

**Syllabus coverage.** Image Preprocessing (11 steps)

## 1. How do you resize an image without moving its label to the wrong place?

An image and its annotations share a coordinate system. Scaling, cropping or flipping must move both consistently. Brightness changes affect intensities but usually leave the coordinates alone.

![Image Preprocessing · Apply the same sampled geometry to pixels and box corners. Check alignment after clipping and before training.](../diagrams/12_image_preprocessing.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $u,v$ | horizontal and vertical coordinates |
| $s_x,s_y$ | resize factors |
| $t_x,t_y$ | translations |
| $P$ | homogeneous point columns |
| $H$ | affine transformation |

$$
P'=HP,\quad H=\begin{bmatrix}s_x&0&t_x\\0&s_y&t_y\\0&0&1\end{bmatrix}\tag{1}
$$

The extra coordinate one makes translation linear in homogeneous coordinates. Compose operations right to left. Resample output pixels using the inverse mapping. For a training channel with mean m and positive standard deviation s, normalize intensity I by

$$
Z=(I-m)/s\tag{2}
$$

Estimate statistics only on training images or use the pretrained model's documented convention. Use nearest-neighbor interpolation for discrete masks. Crop away empty boxes after coordinate transformation and clipping.

## 3. A worked example

Multiply **Scale then shift** by **Corners**. Predict the shape of **Mapped corners** and compute its top-left entry.

![Scale then shift times Corners gives Mapped corners](../diagrams/matrix/12_image_preprocessing.svg)

$$
\begin{bmatrix}2&0&1\\0&2&-1\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&3\\2&4\\1&1\end{bmatrix}=\begin{bmatrix}3&7\\3&7\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (0)(2) + (1)(1)=3$. The lower coordinate pair (1,2) becomes (3,3). The other becomes (7,7). The continuous area grows fourfold before clipping.

### Does cropping commute with scaling?

Scale coordinate x by two and subtract a crop offset of three. Reverse the order.

$$
2x-3\ne 2(x-3)=2x-6\tag{4}
$$

The difference is three pixels. Record the actual operation order.

## 4. Why avoid bilinear interpolation for class IDs?

It mixes numeric identifiers and can manufacture classes absent in the source.

### Which images should share a split?

All crops and augmentations of one original should stay together. Further group by subject when testing new subjects.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Output resolution | retained detail | small objects disappear | high memory demand |

**Strength.** Paired geometry maintains annotation alignment.

**Assumptions and limitations.** Flips can invalidate directional labels. Check class semantics.

**Time and space.** Bilinear resampling of h by w outputs with c channels takes $O(hwc)$ work and output space.

| Method or check | How to use it |
|---|---|
| **Decode** | Check corrupt files. |
| **Orient** | Apply metadata rotation consistently. |
| **Color** | Choose RGB or grayscale. |
| **Resize** | Preserve aspect ratio if necessary. |
| **Antialias** | Filter before shrinking. |
| **Crop** | Update masks and boxes. |
| **Pad** | Record offsets. |
| **Rescale** | Convert intensities to documented units. |
| **Normalize** | Match channel statistics. |
| **Augment** | Sample training-only label-preserving changes. |
| **Layout** | Verify spatial and channel axes before batching. |

## 6. Experiment

Apply the worked transform to a rectangle and invert it. Verify the area ratio algebraically.

<details>
<summary>Worked solution</summary>

The inverse must restore the original points before clipping.

</details>

## 7. Problem set

1. Why avoid bilinear interpolation for class IDs?
2. Which images should share a split?
3. Apply the worked transform to a rectangle and invert it. Verify the area ratio algebraically.

[Open the problem set](../notebooks/12_image_preprocessing.ipynb) · [Scaling and Normalization](../notes/08_scaling.md) · [Data Leakage Prevention](../notes/29_leakage.md)

Further reading · [Images](https://pytorch.org/vision/stable/transforms.html) · [Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

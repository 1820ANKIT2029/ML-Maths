# 08.3h · Copy-Paste Augmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/36_copy_paste.md) · [Lecture](../lectures/36_copy_paste.md) · [Notebook](../notebooks/36_copy_paste.ipynb)

**Syllabus coverage.** Copy-Paste

## 1. How should annotations change when a new foreground object hides part of another?

Copy-Paste transfers an object cut out by its instance mask into another scene. The pasted object gets its own label. Existing visible masks must lose the covered pixels.

![Recipient and foreground → Paste donor in front → Subtract covered pixels](../diagrams/36_copy_paste.svg)

Choose a segmented donor from the training set and align it to a plausible position. Transfer the donor pixels and class, update all covered recipient masks and recompute the visible boxes.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X,D$ | N by c recipient and aligned donor rows |
| $m$ | binary donor mask |
| $M$ | diagonal donor selector |
| $Y$ | N by k recipient object masks |
| $X',Y'$ | updated image and object masks |
| $a'_j,r_j$ | visible area and retained fraction for original object j |

$$
M=\operatorname{diag}(m),\qquad X'=(I-M)X+MD,\qquad Y'=[(I-M)Y,m]\tag{1}
$$

An opaque donor owns each covered position. The remaining area of original instance $j$ equals its original mass minus the overlap with the donor. Indeed $\mathbf1^\top(I-M)Y_{:j}=(\mathbf1-m)^\top Y_{:j}$. Use the nonzero pixel coordinates to find visible box extrema. Keep the class of each surviving instance.

$$
a'_j=\mathbf1^\top Y_{:j}-m^\top Y_{:j},\qquad r_j=\frac{a'_j}{\mathbf1^\top Y_{:j}}\tag{2}
$$

Here $r_j$ is the retained fraction for an initially nonempty object. Remove vanished instances and follow the dataset policy for partially visible instances. This equation uses visible masks. Amodal masks describing complete hidden objects need different treatment.

## 3. A worked example

Use **Recipient keep map** as the left matrix and **Old masks** as the right. Predict the shape of **Visible remnants** and compute the top-left entry.

![Recipient keep map times Old masks gives Visible remnants](../diagrams/matrix/36_copy_paste.svg)

$$
\begin{bmatrix}1&0&0&0\\0&0&0&0\\0&0&0&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}=\begin{bmatrix}1&0\\0&0\\0&0\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(1) + (0)(0) + (0)(0)=1$. Each recipient mask keeps one of two pixels. The pasted mask covers positions two and three. After appending that mask every pixel has exactly one owner.

## 4. Why recompute bounding boxes from the visible masks?

If the left half of a rectangular instance becomes hidden, its visible left boundary moves toward the right. Subtracting the hidden area alone does not determine its new extreme coordinates.

### Why does paste order matter?

At a pixel covered by two donors, the last opaque donor owns the final value. The first donor retains $m_1(1-m_2)$, where the binary masks describe coverage. Reversing order changes which object owns the intersection, even if total foreground area stays fixed.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Pasted objects | occlusion and variety | few new contexts | overcrowding |

**Strength.** Rare objects can appear in more training scenes.

**Assumptions and limitations.** Implausible scale, shadows or cutout edges may become shortcuts. Use training donors only.

**Time and space.** A dense update with $k$ masks and $c$ channels costs $O(N(k+c))$ work and output space.

## 6. Experiment

Sweep a donor over a recipient mask and compare retained area with the overlap formula. Verify ownership in the worked example.

<details>
<summary>Interpret the diagnostic</summary>

At complete coverage the recipient mask disappears. Pixels cannot belong to both visible foregrounds.

</details>

## 7. Problem set

1. Why recompute bounding boxes from the visible masks?
2. Use **Recipient keep map** as the left matrix and **Old masks** as the right. Predict the shape of **Visible remnants** and compute the top-left entry.
3. Sweep a donor over a recipient mask and compare retained area with the overlap formula. Verify ownership in the worked example.

[Open the problem set](../notebooks/36_copy_paste.ipynb) · [Instance Segmentation](../notes/05_instance_segmentation.md) · [Mosaic Augmentation](../notes/37_mosaic.md)

Further reading · [Copy-Paste](https://arxiv.org/abs/2012.07177)

# 08.3i · Mosaic Augmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/37_mosaic.md) · [Lecture](../lectures/37_mosaic.md) · [Notebook](../notebooks/37_mosaic.ipynb)

**Syllabus coverage.** Mosaic (YOLO-style)

## 1. How can objects from four photographs share one detection target?

Mosaic places differently scaled and cropped training images on one canvas. A detector sees new combinations of object sizes and backgrounds. Labels must be carried through each tile's own transform.

![Four source tiles → Clip at the tile border → Keep visible intersection](../diagrams/37_mosaic.svg)

Select four training images and assign a different transform to each. Copy the visible tiles, move all box coordinates and intersect every annotation with its destination tile before combining targets.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $s_x,s_y$ | horizontal and vertical scales |
| $t_x,t_y$ | translations including crop offsets |
| $p$ | homogeneous box corner |
| $H$ | tile transform |
| $R$ | visible tile rectangle |
| $p'$ | transformed homogeneous corner |
| $B',B_{\rm vis}$ | transformed box and clipped box |
| $r$ | fraction of box area kept |

$$
p'=Hp,\qquad H=\begin{bmatrix}s_x&0&t_x\\0&s_y&t_y\\0&0&1\end{bmatrix}\tag{1}
$$

Transform all corners and form the axis-aligned envelope $B'$. Intersect that box with the part of the tile actually visible on the canvas. For continuous edges, widths and heights are coordinate differences clipped below at zero.

$$
B_{\rm vis}=B'\cap R,\qquad r=\frac{\operatorname{area}(B_{\rm vis})}{\operatorname{area}(B')}\tag{2}
$$

For a positive-area transformed box, $r$ is the fraction surviving the crop. Drop empty boxes and handle small fragments consistently. Train on the union of transformed annotations. At validation measure ordinary images under their intended preprocessing.

## 3. A worked example

Use **Tile map** as the left matrix and **Opposite corners** as the right. Predict the shape of **Canvas corners** and compute the top-left entry.

![Tile map times Opposite corners gives Canvas corners](../diagrams/matrix/37_mosaic.svg)

$$
\begin{bmatrix}1/2&0&4\\0&1/2&2\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&8\\0&4\\1&1\end{bmatrix}=\begin{bmatrix}4&8\\2&4\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(0) + (0)(0) + (4)(1)=4$. The box becomes $[4,8]\times[2,4]$. A tile ending at horizontal coordinate seven leaves width three of four, so the retained area fraction is 0.75.

## 4. Does clipping commute with a translation?

For interval $[2,6]$ and fixed window $[0,4]$, clipping before a shift of minus two gives $[0,2]$. Shifting first yields $[0,4]$. Clip against the correct window in each coordinate frame.

### How can one crop reduce both dimensions?

A transformed box four units wide and three high has area twelve. Clipping to width three and height two leaves area six and a retained fraction of one half. Width-only accounting would incorrectly report three quarters.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Mosaic probability | composite frequency | limited scale variation | seam overfitting |

**Strength.** Four contexts can expose varied object scales per input.

**Assumptions and limitations.** Tiny fragments can become label noise. A tile boundary can cut through a target even inside the full canvas.

**Time and space.** A canvas with $N$ pixels and $k$ boxes needs $O(N+k)$ work and output space for fixed channels.

## 6. Experiment

Build a four-tile canvas, mark its seams and sweep the right boundary of the tile containing the example box.

<details>
<summary>Interpret the diagnostic</summary>

The displayed box should be clipped at seven. The recovered fraction is 0.75 there and one at eight.

</details>

## 7. Problem set

1. Does clipping commute with a translation?
2. Use **Tile map** as the left matrix and **Opposite corners** as the right. Predict the shape of **Canvas corners** and compute the top-left entry.
3. Build a four-tile canvas, mark its seams and sweep the right boundary of the tile containing the example box.

[Open the problem set](../notebooks/37_mosaic.ipynb) · [Object Detection in 2D and 3D](../notes/03_object_detection.md) · [Copy-Paste Augmentation](../notes/36_copy_paste.md)

Further reading · [YOLOv4](https://arxiv.org/abs/2004.10934)

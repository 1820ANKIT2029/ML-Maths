# 08.3i · Mosaic Augmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/37_mosaic.md) · [Lecture](../lectures/37_mosaic.md) · [Notebook](../notebooks/37_mosaic.ipynb)

### 1. The Big Picture (What & Why)

**How can objects from four photographs share one detection target?**

Mosaic places differently scaled and cropped training images on one canvas. A detector sees new combinations of object sizes and backgrounds. Labels must be carried through each tile's own transform.

### 2. How It Works (Intuition & Algorithm)

~~~text
choose four images
   |
   +--> resize and place
   |
   +--> clip to tiles
   |
   +--> merge boxes
~~~

Select four training images and assign a different transform to each. Copy the visible tiles, move all box coordinates and intersect every annotation with its destination tile before combining targets.

### 3. Visual / Diagram

![Four source tiles → Clip at the tile border → Keep visible intersection](../diagrams/37_mosaic.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Use **Tile map** as the left matrix and **Opposite corners** as the right. Predict the shape of **Canvas corners** and compute the top-left entry.

![Tile map times Opposite corners gives Canvas corners](../diagrams/matrix/37_mosaic.svg)

$$
\begin{bmatrix}1/2&0&4\\0&1/2&2\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&8\\0&4\\1&1\end{bmatrix}=\begin{bmatrix}4&8\\2&4\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(0) + (0)(0) + (4)(1)=4$. The box becomes $[4,8]\times[2,4]$. A tile ending at horizontal coordinate seven leaves width three of four, so the retained area fraction is 0.75.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Mosaic probability | composite frequency | limited scale variation | seam overfitting |

**Strength.** Four contexts can expose varied object scales per input.

**Assumptions and limitations.** Tiny fragments can become label noise. A tile boundary can cut through a target even inside the full canvas.

**Time and space.** A canvas with $N$ pixels and $k$ boxes needs $O(N+k)$ work and output space for fixed channels.

### 6. Practical Checks & Companion Notebook

**Experiment.** Build a four-tile canvas, mark its seams and sweep the right boundary of the tile containing the example box.

**Sanity check.** The displayed box should be clipped at seven. The recovered fraction is 0.75 there and one at eight.

[Open the problem set](../notebooks/37_mosaic.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does clipping commute with a translation?**

<details>
<summary>Worked answer</summary>

For interval $[2,6]$ and fixed window $[0,4]$, clipping before a shift of minus two gives $[0,2]$. Shifting first yields $[0,4]$. Clip against the correct window in each coordinate frame.

</details>

**Related topics.** [Object Detection in 2D and 3D](../notes/03_object_detection.md) · [Copy-Paste Augmentation](../notes/36_copy_paste.md)

Further reading · [YOLOv4](https://arxiv.org/abs/2004.10934)

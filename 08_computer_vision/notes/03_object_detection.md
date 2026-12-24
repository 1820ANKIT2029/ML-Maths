# 08.1c · Object Detection in 2D and 3D

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_object_detection.md) · [Lecture](../lectures/03_object_detection.md) · [Notebook](../notebooks/03_object_detection.ipynb)

### 1. The Big Picture (What & Why)

**How can a detector find several objects when the number of objects is unknown?**

Detection pairs a category with a box. A road scene may contain several cars. The detector scores candidate locations and adjusts each proposed box. A 3D box also encodes depth, height and often orientation.

### 2. How It Works (Intuition & Algorithm)

~~~text
candidate features
   |
   +--> class and box heads
   |
   +--> match to objects
   |
   +--> filter duplicates
~~~

Score candidate locations and refine their geometry. During training compare candidates with annotations. During inference rank them by confidence and resolve duplicates before measuring detections.

### 3. Visual / Diagram

![Two candidate regions → Intersection and union → A box can also have depth](../diagrams/03_object_detection.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $F$ | N candidate rows of width d |
| $W_c,W_b$ | class and coordinate projections |
| $P$ | class probabilities |
| $B$ | decoded boxes |
| $Y$ | class targets including background |
| $\mathcal M$ | matched candidate indices |
| $T_i$ | target box |
| $L,\lambda$ | joint loss and localization weight |
| $\operatorname{IoU}$ | intersection area or volume divided by union |

$$
P=\operatorname{softmax}_{\rm row}(FW_c),\qquad B=\operatorname{decode}(FW_b)\tag{1}
$$

One possible head predicts centers and positive sizes. Subtract and add half the size to recover corners. In 3D use three center coordinates, three side lengths and a rotation. Intersection over union (IoU) divides common area or volume by union. Train classification on labeled candidates and localize only matched ones.

$$
L=-\langle Y,\log P\rangle_F/N+\frac{\lambda}{\max(1,|\mathcal M|)}\sum_{i\in\mathcal M}(1-\operatorname{IoU}(B_i,T_i))\tag{2}
$$

The coefficient $\lambda$ balances units. When evaluating, sort by score and match each target at most once. Greedy nonmaximum suppression removes lower-scored predictions overlapping a retained box above a chosen threshold. This can remove nearby distinct objects.

#### Worked example

Use **Corner transform** as the left matrix and **Center and size** as the right. Predict the shape of **Box corners** and compute the top-left entry.

![Corner transform times Center and size gives Box corners](../diagrams/matrix/03_object_detection.svg)

$$
\begin{bmatrix}1&0&-1/2&0\\0&1&0&-1/2\\1&0&1/2&0\\0&1&0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}5\\4\\4\\2\end{bmatrix}=\begin{bmatrix}3\\3\\7\\5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(5) + (0)(4) + (-1/2)(4) + (0)(2)=3$. The continuous rectangle extends from $(3,3)$ to $(7,5)$ with area eight. Shifting it one unit right leaves intersection six, union ten and IoU 0.6.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Suppression IoU | duplicate tolerance | nearby objects merged | repeated detections |

**Strength.** Explicit boxes support counting and localization.

**Assumptions and limitations.** Rotated boxes need geometric intersection. An enclosing horizontal box can inflate overlap.

**Time and space.** For $N$ boxes pairwise suppression costs $O(N^2)$ time with $O(N)$ streaming storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Translate equal rectangles horizontally, then repeat with a vertical separation in 3D. Compare overlaps.

**Sanity check.** The one-unit shift gives 0.6 in the plane. Disjoint height intervals force every volume overlap to zero.

[Open the problem set](../notebooks/03_object_detection.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can 2D IoU be perfect while 3D IoU is zero?**

<details>
<summary>Worked answer</summary>

Yes. Two cuboids can share a footprint yet have disjoint vertical ranges. Their bird's-eye projection has IoU one and their common volume is zero.

</details>

**Related topics.** [Instance Segmentation](../notes/05_instance_segmentation.md) · [3D Object Detection and LiDAR](../notes/10_lidar_detection.md)

Further reading · [YOLO](https://arxiv.org/abs/1506.02640) · [PointPillars](https://arxiv.org/abs/1812.05784)

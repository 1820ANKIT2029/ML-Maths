# 06.2j · Object Detection

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/20_detection.md) · [Full lecture](../lectures/20_detection.md) · [Problem set](../notebooks/20_detection.ipynb)

**Syllabus coverage.** Object Detection (R-CNN, Fast/Faster R-CNN, YOLO v1-v8, SSD, RetinaNet, FPN)

## 1. How can many overlapping predictions describe one object?

A detector scans nearby locations and proposes several boxes for the same bicycle. A useful output must localize, label and resolve duplicates.

Detection predicts a variable-size set of boxes, labels and confidence scores from image features.

![feature pyramid → box and class heads → score candidates → filter duplicates](../diagrams/20_detection.svg)

## 2. Mathematical formulation

Generate candidates, assign supervision by matching to labeled objects, then learn scores and coordinates. At inference remove duplicate hypotheses.

| Symbol | Meaning and shape |
|---|---|
| $F$ | N candidate features |
| $W$ | head weights |
| $B_i$ | predicted box |
| $T_i$ | matched target |
| $P$ | set of positive matches |
| $Z,U$ | class logits and box offsets |
| $L_{\rm class}$ | classification loss over supervised candidates |

$$
[Z,U]=FW,\quad B_i=\operatorname{decode}(U_i)\tag{1}
$$

Class logits $Z$ score objects. The four columns of $U$ give box parameters in a simple class-independent head. Foreground matching determines which candidates receive localization gradients.

$$
L=L_{\rm class}+\frac{\lambda}{\max(1,|P|)}\sum_{i\in P}(1-\operatorname{IoU}(B_i,T_i))\tag{2}
$$

IoU divides intersection area by union. The illustrative loss gives localization weight $\lambda$. At inference, greedy nonmaximum suppression keeps the highest score and removes sufficiently overlapping lower-scored boxes in the same class. A high overlap can also occur between distinct nearby objects.

**Key assumptions.** A training box needs an assignment rule, a consistent coordinate convention and a policy for unmatched candidates. Suppression also depends on class and overlap thresholds.

#### Where do the candidate boxes come from?

**R-CNN** processes each proposal separately. **Fast R-CNN** shares the image feature map and pools each region from it. **Faster R-CNN** also learns the proposals. **FPN** combines a coarse semantic map with finer lateral features, giving multiple scales to a detector. **SSD** predicts at several resolutions in one pass. **RetinaNet** uses focal loss to reduce the contribution of easy background examples.

**YOLO v1** assigns predictions to grid cells. **v2** introduces anchor templates and **v3** predicts at three scales. **v4** and **v5** use cross-stage partial blocks and mosaic augmentation. **v6** emphasizes deployment efficiency, **v7** studies efficient layer aggregation and **v8** uses an anchor-free head. These versions come from several teams. See the [YOLO review](https://arxiv.org/abs/2304.00501).

For an anchor with center $x_a$ and width $w_a>0$, a common decoding rule is $x=x_a+w_a u_x,\ w=w_a\exp(u_w)$. A zero offset preserves the anchor. An anchor-free distance head can instead predict four distances from a point to the box sides.

## 3. A worked example

Find entry $(1,1)$ of **Corners** by pairing the first row of **Corner map** with the first column of **Center and size**. Predict the output shape first.

![Corner map times Center and size gives Corners.](../diagrams/matrix/20_detection.svg)

$$
\begin{bmatrix}1&0&-1/2&0\\0&1&0&-1/2\\1&0&1/2&0\\0&1&0&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\3\\4\\2\end{bmatrix}=\begin{bmatrix}2\\2\\6\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(4) + (0)(3) + (-1/2)(4) + (0)(2)=2$. Center $(4,3)$, width 4 and height 2 become corners $(2,2,6,4)$. Use a consistent coordinate convention before comparing boxes.

## 4. Why is plain IoU loss problematic for disjoint boxes?

Translating one box slightly while the boxes remain disjoint leaves intersection zero. IoU supplies no position gradient in this open region. A center-distance term or generalized overlap criterion supplies additional information.

### How sensitive is overlap to small shifts?

Slide one unit square horizontally by $u\in[0,1]$ against another. Intersection has area $1-u$ and union has area $1+u$.

$$
J(u)=\frac{1-u}{1+u},\qquad J(u)\ge1/2\iff u\le1/3.\tag{4}
$$

A displacement of one third of the width is already at the 0.5 threshold. A fixed pixel shift is more severe for small boxes.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| NMS threshold | overlap allowed | nearby objects suppressed | duplicates retained |

**Strength.** Joint classification and localization use shared features.

**Limitation.** Matching and postprocessing affect measured recall.

**Time and space.** Dense heads take $O(Ndk)$ work for input width $d$ and $k$ outputs. Naive suppression takes $O(N^2)$ comparisons and can use linear memory.

## 6. Experiment

Implement same-class greedy suppression on three boxes. Sweep the overlap threshold and count retained boxes.

<details>
<summary>Interpret the result</summary>

The second box is a shifted duplicate. The third is separate and should always survive.

</details>

## 7. Problem set

1. Why is plain IoU loss problematic for disjoint boxes?
2. Find entry $(1,1)$ of **Corners** by pairing the first row of **Corner map** with the first column of **Center and size**. Predict the output shape first.
3. Implement same-class greedy suppression on three boxes. Sweep the overlap threshold and count retained boxes.

[Work through the calculations](../notebooks/20_detection.ipynb) · [Image Segmentation](../notes/21_segmentation.md) · [Evaluation Metrics](../notes/23_vision_metrics.md)

Further reading · [Research paper · arXiv 1506.02640](https://arxiv.org/abs/1506.02640)

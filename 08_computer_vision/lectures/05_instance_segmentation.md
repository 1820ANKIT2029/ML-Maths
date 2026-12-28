# 08.1e · Instance Segmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/05_instance_segmentation.md) · [Lecture](../lectures/05_instance_segmentation.md) · [Notebook](../notebooks/05_instance_segmentation.ipynb)

**Syllabus coverage.** Instance Segmentation

## 1. Where does one object end and the next begin?

Instance segmentation gives each object its own mask. Two touching cars can form a single connected foreground region, yet a counting system needs two distinct identities.

![Original scene → Object identities → Separate binary masks](../diagrams/05_instance_segmentation.svg)

Separate candidate objects before labeling the pixels inside each region. Project every mask back to the same canvas and enforce one-to-one matches during evaluation.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $F$ | n matched region rows by d |
| $W$ | d by S mask projection |
| $P$ | n by S probabilities |
| $Y$ | n matched target masks |
| $G$ | m ground-truth masks on a shared evaluation grid |
| $M$ | n binary predictions on the evaluation grid |
| $I,J$ | n by m intersection counts and IoU scores |
| $\sigma$ | entrywise sigmoid |

$$
P=\sigma(FW),\quad L_{\rm mask}=-\frac{\langle Y,\log P\rangle_F+\langle1-Y,\log(1-P)\rangle_F}{nS}\tag{1}
$$

Here the sigmoid acts independently on each region pixel and ones broadcast over entries. Mask R-CNN aligns sampled region features using RoIAlign. Average the Bernoulli losses over the $nS$ positive-region pixel targets when $nS>0$. With no positive regions skip the mask term. Retain the detection losses. For evaluation place thresholded masks $M$ and targets on one image grid.

$$
I=MG^\top,\quad J_{ij}=\frac{I_{ij}}{(M\mathbf1)_i+(G\mathbf1)_j-I_{ij}}\tag{2}
$$

At evaluation, n counts proposals and S counts full-image pixels. Compare nonempty masks so the union is positive. The dot product counts pixels that belong to both binary masks. Subtract that intersection once from their summed areas. Match predictions to same-class objects using scores and IoU. Multiple predictions of one object should not count as multiple successes.

## 3. A worked example

Use **Predicted masks** as the left matrix and **True masks transpose** as the right. Predict the shape of **Intersections** and compute the top-left entry.

![Predicted masks times True masks transpose gives Intersections](../diagrams/matrix/05_instance_segmentation.svg)

$$
\begin{bmatrix}1&1&0&0\\0&1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}=\begin{bmatrix}2&0\\1&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1) + (0)(0) + (0)(0)=2$. Prediction two intersects the first target once and the second twice. Its second-target IoU is $2/(3+2-2)=2/3$.

## 4. Can collapsing identities improve a metric?

The union of both example predictions covers all four foreground pixels, giving semantic IoU one. Instance comparison still detects the extra pixel in prediction two.

### What if the detector predicts the same mask twice?

With one true object and two perfect identical predictions, only one match is possible. Counts are $TP=1$, $FP=1$, $FN=0$. Precision is 0.5 and recall one, even though each individual mask has perfect overlap.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Mask cutoff | foreground membership | bleeding edges | thin parts lost |

**Strength.** Separate masks enable counting and tracking.

**Assumptions and limitations.** Poor proposals can cap mask recall. Evaluate matched mask quality and missed instances separately.

**Time and space.** Comparing $n$ masks with $m$ targets over $S$ pixels costs $O(nmS)$ time and $O(nm)$ score storage.

## 6. Experiment

Calculate all mask overlaps and measure how many targets survive one-to-one matching as the required IoU rises.

<details>
<summary>Interpret the diagnostic</summary>

At threshold 0.5 both match. A threshold above two thirds leaves only the first.

</details>

## 7. Problem set

1. Can collapsing identities improve a metric?
2. Use **Predicted masks** as the left matrix and **True masks transpose** as the right. Predict the shape of **Intersections** and compute the top-left entry.
3. Calculate all mask overlaps and measure how many targets survive one-to-one matching as the required IoU rises.

[Open the problem set](../notebooks/05_instance_segmentation.ipynb) · [Object Detection in 2D and 3D](../notes/03_object_detection.md) · [Panoptic Segmentation](../notes/06_panoptic_segmentation.md)

Further reading · [Mask R-CNN](https://arxiv.org/abs/1703.06870)

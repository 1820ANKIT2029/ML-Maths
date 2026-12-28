# 08.1f · Panoptic Segmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/06_panoptic_segmentation.md) · [Lecture](../lectures/06_panoptic_segmentation.md) · [Notebook](../notebooks/06_panoptic_segmentation.ipynb)

### 1. The Big Picture (What & Why)

**How do we label every pixel while keeping separate object identities?**

Panoptic segmentation combines countable objects such as cars with background regions such as road. Every evaluated pixel receives a semantic category and a segment identifier. Accepted segments cannot overlap.

### 2. How It Works (Intuition & Algorithm)

~~~text
semantic regions
   |
   +--> instance masks
   |
   +--> resolve overlap
   |
   +--> panoptic partition
~~~

First decide which pixels represent individual things and which belong to regions such as sky. Resolve competing ownership and assign a single segment to each evaluated pixel before matching.

### 3. Visual / Diagram

![Original scene → Disjoint objects and region → One owner for every pixel](../diagrams/06_panoptic_segmentation.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $M,G$ | predicted and true segment indicators by pixel |
| $J$ | pairwise IoU matrix |
| $\mathcal T$ | same-class pairs with IoU above one half |
| $TP,FP,FN$ | matched, extra and missing counts |
| $I$ | pixel intersection counts |
| $\mathrm{PQ},\mathrm{SQ},\mathrm{RQ}$ | panoptic, segmentation and recognition quality |

$$
I=MG^\top,\qquad \mathrm{PQ}=\frac{\sum_{(i,j)\in\mathcal T}J_{ij}}{TP+\tfrac12 FP+\tfrac12 FN}\tag{1}
$$

The intersection counts $I$ give each IoU after division by the corresponding union. For a class with matches multiply and divide the score by $TP$. This separates boundary accuracy from success in recognizing whole segments.

$$
\mathrm{SQ}=\frac{\sum_{(i,j)\in\mathcal T}J_{ij}}{TP},\quad \mathrm{RQ}=\frac{2TP}{2TP+FP+FN},\quad \mathrm{PQ}=\mathrm{SQ}\,\mathrm{RQ}\tag{2}
$$

Compute panoptic quality per class before averaging. With no matches and a positive denominator PQ is zero while mean matched IoU is undefined. Specify the void and absent-class rules. This is an evaluation measure, while training can use semantic and instance losses.

#### Worked example

Use **Predicted partition** as the left matrix and **True partition transpose** as the right. Predict the shape of **Shared pixels** and compute the top-left entry.

![Predicted partition times True partition transpose gives Shared pixels](../diagrams/matrix/06_panoptic_segmentation.svg)

$$
\begin{bmatrix}1&1&1&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}=\begin{bmatrix}2&1\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1) + (1)(0) + (0)(0)=2$. Assume two objects of one class. The diagonal IoUs are $2/3$ and $1/2$. Only the first passes the strict cutoff. One extra and one missing object give PQ $1/3$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum region area | small segments retained | noisy fragments | small objects missing |

**Strength.** PQ separates recognition from segmentation quality.

**Assumptions and limitations.** The uniqueness argument requires disjoint segments. Do not tune the official evaluation cutoff.

**Time and space.** One scan over $S$ pixels counts intersections in expected $O(S)$ time with storage proportional to observed segment pairs.

### 6. Practical Checks & Companion Notebook

**Experiment.** Hold the matched overlaps fixed and increase the number of missed segments. Compare SQ, RQ and PQ.

**Sanity check.** SQ stays fixed. PQ falls entirely through the recognition factor.

[Open the problem set](../notebooks/06_panoptic_segmentation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why is the strict threshold important?**

<details>
<summary>Worked answer</summary>

An IoU above one half requires the intersection to cover more than half the target. Two disjoint predictions cannot both do that. Swapping the roles of prediction and target shows that a single prediction also cannot qualify for two disjoint targets. Exactly half could allow a tie.

</details>

**Related topics.** [Semantic Segmentation](../notes/04_semantic_segmentation.md) · [Instance Segmentation](../notes/05_instance_segmentation.md)

Further reading · [Panoptic Segmentation](https://arxiv.org/abs/1801.00868)

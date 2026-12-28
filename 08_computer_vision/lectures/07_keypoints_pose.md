# 08.1g · Keypoint Detection and Pose Estimation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_keypoints_pose.md) · [Lecture](../lectures/07_keypoints_pose.md) · [Notebook](../notebooks/07_keypoints_pose.ipynb)

**Syllabus coverage.** Keypoint Detection & Pose Estimation

## 1. How can a heatmap become a joint coordinate?

Pose estimation represents a person or object with landmarks and their connections. A network can predict a spatial score map for each joint, preserving uncertainty before reducing it to a coordinate.

![Knee likelihood → Peak or expected location → Link related landmarks](../diagrams/07_keypoints_pose.svg)

Predict a score at every candidate grid position for each landmark. Normalize each grid, read off either its peak or its weighted center and map the estimate back through preprocessing.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | K joints by S grid logits |
| $G$ | S by 2 pixel centers |
| $P$ | position probabilities per joint |
| $\tau$ | positive temperature |
| $Y$ | K by 2 true coordinates |
| $m$ | K visibility indicators |
| $\hat Y$ | K predicted coordinate pairs |
| $L$ | mean half-squared error for visible landmarks |

$$
P=\operatorname{softmax}_{\rm row}(H/\tau),\qquad \hat Y=PG\tag{1}
$$

A coordinate is a weighted average of candidate positions. Compare visible predictions against their annotated coordinates with a squared distance. The quotient rule gives $\partial P_{ki}/\partial H_{kj}=P_{ki}(\mathbf1[i=j]-P_{kj})/\tau$. Multiply by $G_{i:}$ and sum over $i$ to obtain the coordinate derivative.

$$
L=\frac{\|\operatorname{diag}(m)(\hat Y-Y)\|_F^2}{2\mathbf1^\top m},\quad \frac{\partial\hat Y_{k:}}{\partial H_{kj}}=\frac{P_{kj}}{\tau}(G_{j:}-\hat Y_{k:})\tag{2}
$$

For binary $m$, take the dot product of this derivative with $m_k(\hat Y_{k:}-Y_{k:})/\sum_i m_i$ to get $\partial L/\partial H_{kj}$. Increasing a logit moves the expected coordinate toward its grid point. Use binary visibility with at least one labeled joint. In multi-person scenes, an association step such as part affinity scoring must group landmarks by person.

## 3. A worked example

Use **Joint weights** as the left matrix and **Grid centers** as the right. Predict the shape of **Joint positions** and compute the top-left entry.

![Joint weights times Grid centers gives Joint positions](../diagrams/matrix/07_keypoints_pose.svg)

$$
\begin{bmatrix}1/10&3/5&3/10\\7/10&1/5&1/10\end{bmatrix}\quad\times\quad\begin{bmatrix}0&0\\2&0\\2&2\end{bmatrix}=\begin{bmatrix}9/5&3/5\\3/5&1/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/10)(0) + (3/5)(2) + (3/10)(2)=9/5$. The first location is $(1.8,0.6)$. It lies between pixel centers. Multiply by output stride and account for any crop offset when returning to the original image.

## 4. Can a symmetric heatmap recover a unique mode?

Equal mass at $(0,0)$ and $(4,0)$ has mean $(2,0)$ even when the center has zero mass. Retain separate peaks when multiple subjects are possible.

### How does heatmap stride limit precision?

Suppose grid centers are eight image pixels apart. Rounding to the nearest center gives at most four pixels of error along each axis inside a complete cell. The farthest corner is $\sqrt{4^2+4^2}=4\sqrt2$ pixels away. A weighted center is not restricted to these discrete locations.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | heatmap sharpness | unstable peaks | coordinates drift to center |

**Strength.** Soft coordinates permit subpixel predictions.

**Assumptions and limitations.** Two plausible peaks can average to an implausible joint. Track errors relative to object scale.

**Time and space.** The spatial expectation takes $O(KS)$ work and stores $O(KS)$ probabilities.

## 6. Experiment

Move the temperature from sharp to diffuse and trace the first coordinate in both axes.

<details>
<summary>Interpret the diagnostic</summary>

At temperature one recover the worked location. High temperature approaches the centroid of the grid.

</details>

## 7. Problem set

1. Can a symmetric heatmap recover a unique mode?
2. Use **Joint weights** as the left matrix and **Grid centers** as the right. Predict the shape of **Joint positions** and compute the top-left entry.
3. Move the temperature from sharp to diffuse and trace the first coordinate in both axes.

[Open the problem set](../notebooks/07_keypoints_pose.ipynb) · [Optical Flow](../notes/08_optical_flow.md) · [Geometric Augmentation](../notes/29_geometric_augmentation.md)

Further reading · [Part Affinity Fields](https://arxiv.org/abs/1611.08050)

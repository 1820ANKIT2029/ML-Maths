# 08.1i · Monocular and Stereo Depth Estimation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_depth_estimation.md) · [Lecture](../lectures/09_depth_estimation.md) · [Notebook](../notebooks/09_depth_estimation.ipynb)

**Syllabus coverage.** Depth Estimation (monocular & stereo)

## 1. Why does a one-pixel matching error matter more for a distant object?

Depth estimation assigns distance along the camera axis to each visible point. Stereo uses parallax between calibrated cameras. A single image needs additional cues, learned priors or measurements to determine metric scale.

![Two camera centers → Matched positions → Farther gives less shift](../diagrams/09_depth_estimation.svg)

Match corresponding points on rectified scanlines and convert their pixel separation to depth. Compare with a monocular prediction to identify what information the second view supplies.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X,Y,Z$ | point coordinates in the left camera |
| $f$ | focal length in pixels |
| $B$ | baseline in meters |
| $c_x,c_y$ | principal point |
| $u_L,u_R$ | matched horizontal pixels |
| $d$ | disparity |
| $v$ | shared image row after rectification |
| $\delta d$ | small disparity perturbation in pixels |

$$
Z\begin{bmatrix}u_L\\v\\1\end{bmatrix}=\begin{bmatrix}f&0&c_x\\0&f&c_y\\0&0&1\end{bmatrix}\begin{bmatrix}X\\Y\\Z\end{bmatrix}\tag{1}
$$

For a right camera translated by $B$ along the common horizontal axis, replace $X$ with $X-B$. With rectified cameras and equal principal points, subtraction cancels the unknown horizontal coordinate and principal point.

$$
d=u_L-u_R=fB/Z,\qquad Z=fB/d,\quad \frac{\partial Z}{\partial d}=-fB/d^2\tag{2}
$$

Subtraction gives $Z(d+\delta d)-Z(d)=-fB\delta d/[d(d+\delta d)]$. For $|\delta d|\ll d$ the magnitude is about $fB|\delta d|/d^2$ meters of depth error. Exclude invalid correspondences and near-zero disparity. A monocular model can learn relative depth from view reconstruction or metric depth from calibrated supervision.

## 3. A worked example

Use **Intrinsics** as the left matrix and **Camera point** as the right. Predict the shape of **Scaled pixels** and compute the top-left entry.

![Intrinsics times Camera point gives Scaled pixels](../diagrams/matrix/09_depth_estimation.svg)

$$
\begin{bmatrix}100&0&40\\0&100&30\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1/2\\5\end{bmatrix}=\begin{bmatrix}300\\200\\5\end{bmatrix}\tag{3}
$$

The first entry is $(100)(1) + (0)(1/2) + (40)(5)=300$. Divide $(300,200,5)$ by its third entry to obtain pixel $(60,40)$. A 0.2 m baseline gives disparity four pixels and recovers five meters.

## 4. What scale ambiguity affects one camera?

Replacing $(X,Y,Z)$ by $s(X,Y,Z)$ for positive $s$ leaves the projected ratios unchanged. Known sizes, motion scale or training priors can reduce that ambiguity.

### How does doubling the baseline change sensitivity?

At fixed depth $Z$, substituting $d=fB/Z$ gives $|\partial Z/\partial d|=Z^2/(fB)$. Doubling $B$ halves this sensitivity for fixed disparity uncertainty. The gain assumes a reliable match remains visible in both cameras.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Disparity range | nearest searchable depth | near points clipped | costly matching |

**Strength.** Stereo provides scale from a known baseline.

**Assumptions and limitations.** Repeated texture, occlusions and calibration error can produce false matches.

**Time and space.** For $N$ pixels and $D$ disparities a dense scalar cost volume uses $O(ND)$ work and space.

## 6. Experiment

Compare exact depth error from a half-pixel perturbation with its first-order approximation.

<details>
<summary>Interpret the diagnostic</summary>

The curves should approach each other for large disparities. Low disparity is the sensitive regime.

</details>

## 7. Problem set

1. What scale ambiguity affects one camera?
2. Use **Intrinsics** as the left matrix and **Camera point** as the right. Predict the shape of **Scaled pixels** and compute the top-left entry.
3. Compare exact depth error from a half-pixel perturbation with its first-order approximation.

[Open the problem set](../notebooks/09_depth_estimation.ipynb) · [3D Object Detection and LiDAR](../notes/10_lidar_detection.md) · [Depth Anything and UniDepth](../notes/28_depth_foundation_models.md)

Further reading · [Monodepth2](https://arxiv.org/abs/1806.01260) · [UniDepth](https://arxiv.org/abs/2403.18913)

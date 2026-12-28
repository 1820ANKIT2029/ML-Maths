# 08.2k · Depth Anything and UniDepth

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/28_depth_foundation_models.md) · [Lecture](../lectures/28_depth_foundation_models.md) · [Notebook](../notebooks/28_depth_foundation_models.ipynb)

**Syllabus coverage.** Depth Anything & UniDepth

## 1. Can a depth map rank points correctly while getting every distance wrong?

Relative monocular depth estimates ordering and shape up to an ambiguous calibration. Metric depth aims to give physical distances. Distinguish these targets before comparing two depth models or reconstructing 3D positions.

![A relative ordering → Metric reference depths → Backproject along a ray](../diagrams/28_depth_foundation_models.svg)

Decide whether the evaluation requires metric distances or only a relative shape. Compare a raw prediction with the reference in that space, then use intrinsics if a point cloud is needed.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $p$ | n predicted values |
| $y$ | n valid reference values |
| $A$ | n by 2 design matrix |
| $w$ | scale and shift |
| $K$ | 3 by 3 camera intrinsics |
| $Z$ | optical-axis depth |
| $u,v$ | horizontal and vertical pixel coordinates |
| $X$ | 3D camera point at axial depth Z |
| $\hat Z_i,Z_i$ | predicted and reference axial depths for pixel i |

$$
A=[p,\mathbf1],\qquad \hat w=\arg\min_w\|Aw-y\|_2^2,\qquad A^\top A\hat w=A^\top y\tag{1}
$$

Setting $2A^\top(Aw-y)=0$ gives the normal equations. The intercept equation gives $w_2=\bar y-w_1\bar p$. Substituting into the slope equation yields $w_1=\sum_i(p_i-\bar p)(y_i-\bar y)/\sum_i(p_i-\bar p)^2$ for nonconstant $p$. This unconstrained fit allows negative scale. If the ordering must be preserved, check polarity and impose the required scale constraint. Fit in a declared space such as depth or inverse depth, using compatible conventions and polarity. Nonconstant predictions are needed to identify both parameters. Per-image alignment with ground truth evaluates relative shape only.

$$
X=ZK^{-1}(u,v,1)^\top,\qquad \operatorname{AbsRel}=\frac1n\sum_i\frac{|\hat Z_i-Z_i|}{Z_i}\tag{2}
$$

For pixel $(u,v)$, $X$ is its 3D camera point with standard pinhole intrinsics. AbsRel compares raw positive-depth targets with predicted metric depths. Depth Anything learns transferable representations using abundant unlabeled images with pseudo-labels. UniDepth estimates metric 3D geometry with learned camera information. Report separately any variant fine-tuned for metric depth.

## 3. A worked example

Use **Scale and bias design** as the left matrix and **Calibration** as the right. Predict the shape of **Reference depths** and compute the top-left entry.

![Scale and bias design times Calibration gives Reference depths](../diagrams/matrix/28_depth_foundation_models.svg)

$$
\begin{bmatrix}1&1\\2&1\\3&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}3\\5\\7\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1)(1)=3$. Predictions $(1,2,3)$ become $(3,5,7)$ after alignment. Ordering was already correct. Perfect aligned fit does not make the raw values accurate in meters.

## 4. Why can a constant map never identify both scale and shift?

When $p=c\mathbf1$, the first design column equals $c$ times the second. Only $cw_1+w_2$ affects the prediction, so the two parameters are not separately identifiable.

### Why distinguish axial depth from distance along a ray?

An unnormalized camera ray $(0.75,0,1)^\top$ at axial depth four gives point $(3,0,4)^\top$. Its Euclidean distance from the camera is five. Using five as its axial depth would erroneously scale every coordinate by $5/4$.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Evaluation depth cap | valid range | distant errors excluded | unreliable far labels |

**Strength.** Dense estimates provide scene structure from one image.

**Assumptions and limitations.** Never use test reference depths to calibrate a claimed raw metric result. Distinguish ray distance from axial depth.

**Time and space.** A two-parameter least-squares fit and pinhole backprojection take $O(n)$ time and $O(n)$ output space.

## 6. Experiment

Compare raw and affine-aligned depth errors as the scale of a nonconstant prediction changes.

<details>
<summary>Interpret the diagnostic</summary>

Aligned residuals should stay near zero. This deliberately uses reference values to illustrate a relative metric.

</details>

## 7. Problem set

1. Why can a constant map never identify both scale and shift?
2. Use **Scale and bias design** as the left matrix and **Calibration** as the right. Predict the shape of **Reference depths** and compute the top-left entry.
3. Compare raw and affine-aligned depth errors as the scale of a nonconstant prediction changes.

[Open the problem set](../notebooks/28_depth_foundation_models.ipynb) · [Monocular and Stereo Depth Estimation](../notes/09_depth_estimation.md) · [3D Reconstruction and SLAM](../notes/11_reconstruction_slam.md)

Further reading · [Depth Anything](https://arxiv.org/abs/2401.10891) · [UniDepth](https://arxiv.org/abs/2403.18913)

# 08.1k · 3D Reconstruction and SLAM

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/11_reconstruction_slam.md) · [Lecture](../lectures/11_reconstruction_slam.md) · [Notebook](../notebooks/11_reconstruction_slam.ipynb)

**Syllabus coverage.** 3D Reconstruction & SLAM

## 1. How can a moving camera estimate both its path and a static scene?

Reconstruction triangulates landmarks from several views. Simultaneous localization and mapping (SLAM) estimates camera motion while maintaining a map. Revisiting a place can reveal drift accumulated along the path.

![Match the same landmark → Odometry accumulates drift → Revisit adds a constraint](../diagrams/11_reconstruction_slam.svg)

Associate tracks across views, triangulate candidate landmarks and refine map and pose estimates together. A verified revisit introduces an additional measurement connecting previously distant parts of the trajectory.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X_j$ | world landmark j |
| $R_i,t_i$ | world-to-camera pose i |
| $K$ | intrinsics |
| $u_{ij}$ | measured 2D point |
| $\pi$ | division by the third coordinate |
| $r$ | stacked reprojection residuals |
| $\Omega$ | observed image and landmark index pairs |
| $J,\delta$ | residual Jacobian and local parameter step |
| $\lambda$ | damping coefficient |

$$
r_{ij}=\pi(K(R_iX_j+t_i))-u_{ij},\qquad L=\tfrac12\sum_{(i,j)\in\Omega}\|r_{ij}\|^2\tag{1}
$$

Here $\Omega$ contains observed camera–point pairs. Bundle adjustment reduces the discrepancy between measured and projected pixels. Stack small pose and landmark increments in $\delta$ and linearize $r(\delta)\approx r+J\delta$ with Jacobian $J$. Minimize $\tfrac12\|r+J\delta\|^2+\tfrac\lambda2\|\delta\|^2$. Its gradient is $J^\top r+J^\top J\delta+\lambda\delta$. Equating it to zero gives the local system, which is positive definite for $\lambda>0$.

$$
(J^\top J+\lambda I)\delta=-J^\top r\tag{2}
$$

Use $\lambda\ge0$ to stabilize the step. Apply rotations through local rotation updates. Fix a reference pose and anchor scale for monocular geometry. Matching a previously seen place adds constraints between distant poses. Reject poor correspondences before trusting a loop closure.

## 3. A worked example

Use **Range differences** as the left matrix and **Free positions** as the right. Predict the shape of **Predicted offsets** and compute the top-left entry.

![Range differences times Free positions gives Predicted offsets](../diagrams/matrix/11_reconstruction_slam.svg)

$$
\begin{bmatrix}1&0\\-1&1\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}1\\1\\2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(2)=1$. A separate origin is anchored at zero. Free positions one and two predict increments one and one, and a loop measurement two. This reduced 1D pose graph illustrates the least-squares step.

## 4. Why fix the origin?

Every difference $(x_j+c)-(x_i+c)$ equals $x_j-x_i$. The unrestricted Jacobian therefore annihilates the all-ones direction and cannot identify absolute translation.

### Where does equal-weight loop closure put the two free positions?

For observed offsets $(1.1,1.1,2)$ the example gives $A^\top A$ with diagonal two and off-diagonal minus one, and $A^\top y=(0,3.1)^\top$. Thus $2x_1=x_2$ and $-x_1+2x_2=3.1$. The best compromise is $(31/30,31/15)$.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Reprojection cutoff | accepted correspondences | good tracks rejected | outliers distort poses |

**Strength.** Multiple views constrain hidden structure.

**Assumptions and limitations.** Pure rotation gives no triangulation baseline. Damping alone cannot set physical scale.

**Time and space.** A dense solve with $p$ variables costs $O(p^3)$ work and $O(p^2)$ memory. Sparse bundle adjustment exploits the observation pattern.

## 6. Experiment

Fit two consecutive odometry measurements and a conflicting loop measurement. Increase loop weight and inspect the final estimated position.

<details>
<summary>Interpret the diagnostic</summary>

The endpoint moves from the odometry total toward the loop measurement. An erroneous closure can move the whole map.

</details>

## 7. Problem set

1. Why fix the origin?
2. Use **Range differences** as the left matrix and **Free positions** as the right. Predict the shape of **Predicted offsets** and compute the top-left entry.
3. Fit two consecutive odometry measurements and a conflicting loop measurement. Increase loop weight and inspect the final estimated position.

[Open the problem set](../notebooks/11_reconstruction_slam.ipynb) · [Monocular and Stereo Depth Estimation](../notes/09_depth_estimation.md) · [NeRF and Instant-NGP](../notes/23_nerf.md)

Further reading · [ORB-SLAM](https://arxiv.org/abs/1502.00956)

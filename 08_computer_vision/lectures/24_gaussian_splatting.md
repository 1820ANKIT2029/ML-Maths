# 08.2g · 3D Gaussian Splatting

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/24_gaussian_splatting.md) · [Lecture](../lectures/24_gaussian_splatting.md) · [Notebook](../notebooks/24_gaussian_splatting.ipynb)

**Syllabus coverage.** 3D Gaussian Splatting

## 1. How does a 3D ellipsoid become a soft ellipse on an image?

Gaussian splatting represents a scene using many colored spatial Gaussians. The renderer projects each visible Gaussian to the image and blends its footprint with other projected shapes in depth order.

![Three-dimensional extent → Projected ellipse → Front-to-back overlap](../diagrams/24_gaussian_splatting.svg)

Transform each Gaussian into camera coordinates, propagate its spread into the image plane and draw its footprint. Resolve visibility by ordering overlapping splats and accumulating their colors.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $\mu,\Sigma$ | 3D center and covariance |
| $R,t$ | camera rotation and translation |
| $\pi$ | perspective projection |
| $J$ | 2 by 3 projection Jacobian evaluated at the splat mean in camera coordinates |
| $S$ | 2 by 2 image covariance |
| $m,u$ | projected center and evaluated pixel coordinate |
| $o_i,c_i$ | peak opacity and view-dependent color of primitive i |
| $a_i(u),c(u)$ | opacity contribution and rendered pixel color |

$$
m=\pi(R\mu+t),\qquad S=JR\Sigma R^\top J^\top\tag{1}
$$

Linearize the projection about the transformed mean. A small displacement $v$ becomes $JRv$. For centered $v$ with covariance $\Sigma$, the linearized covariance is $E[(JRv)(JRv)^\top]=JR\Sigma R^\top J^\top$. The nonlinear projection need not preserve this covariance exactly. A positive screen-space diagonal term can stabilize the inverse for tiny splats.

$$
a_i(u)=o_i e^{-\frac12(u-m_i)^\top S_i^{-1}(u-m_i)},\quad c(u)=\sum_i a_i(u)c_i\prod_{j<i}(1-a_j(u))\tag{2}
$$

At pixel $u$, opacity $o_i$ controls the peak and $c_i$ is the color from the viewing direction. The formula assumes black background and front-to-back order. Optimize positions, rotations, scales, opacity and color against training views. Splitting or removing Gaussians changes spatial detail.

## 3. A worked example

Use **Local projection** as the left matrix and **Covariance times transpose** as the right. Predict the shape of **Screen covariance** and compute the top-left entry.

![Local projection times Covariance times transpose gives Screen covariance](../diagrams/matrix/24_gaussian_splatting.svg)

$$
\begin{bmatrix}2&0&0\\0&2&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&1/2\\0&0\end{bmatrix}=\begin{bmatrix}4&0\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(2)(2) + (0)(0) + (0)(0)=4$. At a point on the optical axis take $J$ with scale two and camera covariance $\operatorname{diag}(1,0.25,1)$. Multiplication gives screen covariance $\operatorname{diag}(4,1)$. Standard deviations are two pixels and one pixel.

## 4. Does swapping two equally opaque splats preserve color?

At opacity one half, red before blue contributes $(0.5,0,0.25)$. Reversing order gives $(0.25,0,0.5)$. The total opacity remains 0.75 but the color changes.

### What happens when the camera distance doubles?

For a small splat centered on the optical axis, lateral image coordinates scale by $f/Z$. Doubling depth halves each projected standard deviation. At a fixed fraction $r\in(0,1)$ of peak opacity, the quadratic form equals $-2\log r$. The ellipse has semiaxes $\sqrt{-2\log r}$ times the principal standard deviations, so its area falls by a factor of four before any minimum pixel footprint.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Minimum footprint | screen-space smoothing | small splats flicker | detail blurred |

**Strength.** Explicit primitives can be rendered by tile-based rasterization.

**Assumptions and limitations.** Linearization is local and can fail for large nearby splats. Ordering affects overlapping colors.

**Time and space.** For $n$ visible splats and $p$ pixel contributions, a simple sort-and-blend model costs $O(n\log n+p)$ time and $O(n)$ primitive storage plus frame buffers.

## 6. Experiment

Draw equal-density contours for the projected covariance and rotate its principal axes. Check that the eigenvalues remain fixed.

<details>
<summary>Interpret the diagnostic</summary>

The ellipse rotates while the ratio of axis lengths stays two.

</details>

## 7. Problem set

1. Does swapping two equally opaque splats preserve color?
2. Use **Local projection** as the left matrix and **Covariance times transpose** as the right. Predict the shape of **Screen covariance** and compute the top-left entry.
3. Draw equal-density contours for the projected covariance and rotate its principal axes. Check that the eigenvalues remain fixed.

[Open the problem set](../notebooks/24_gaussian_splatting.ipynb) · [NeRF and Instant-NGP](../notes/23_nerf.md) · [3D Reconstruction and SLAM](../notes/11_reconstruction_slam.md)

Further reading · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

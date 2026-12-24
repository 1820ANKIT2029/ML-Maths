# 08.2f · NeRF and Instant-NGP

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/23_nerf.md) · [Lecture](../lectures/23_nerf.md) · [Notebook](../notebooks/23_nerf.ipynb)

**Syllabus coverage.** NeRF & Instant-NGP

## 1. How does a neural network render a camera view it has never seen?

A neural radiance field (NeRF) maps a 3D position and viewing direction to density and color. To render one pixel, sample a ray and combine the contributions of points that remain visible behind earlier samples.

![Samples along a ray → Half opacity at every step → Background transmittance](../diagrams/23_nerf.svg)

Construct one camera ray per pixel. Evaluate color and density at ordered positions along it. Multiply each contribution by the light that survived the preceding intervals and supervise the final sum with a known view.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $o,d$ | camera origin and unit ray direction |
| $t_i,\delta_i$ | sample distance and interval length |
| $\sigma_i$ | nonnegative density |
| $C$ | n by 3 sample colors |
| $T_i$ | transmittance before interval i |
| $b$ | background RGB column |
| $x_i$ | sample position along the ray |
| $\alpha_i,w_i$ | interval opacity and visible contribution |
| $\hat c,c_r$ | rendered color and measured color for ray r |
| $R$ | number of training rays |

$$
x_i=o+t_i d,\quad \alpha_i=1-e^{-\sigma_i\delta_i},\quad T_i=\prod_{j<i}(1-\alpha_j)\tag{1}
$$

A homogeneous interval transmits an exponential fraction of the light. Multiplying the surviving fractions gives visibility up to the next interval. The contribution weight $w_i=T_i\alpha_i=T_i-T_{i+1}$ is the portion absorbed there.

$$
\hat c=C^\top w+T_{n+1}b,\qquad L=\frac1R\sum_{r=1}^R\|\hat c_r-c_r\|_2^2\tag{2}
$$

Minimize the color discrepancy across $R$ training rays with observed colors $c_r$. Instant-NGP interpolates learned features from multiple hash-grid resolutions and uses a compact network. This changes feature lookup and training cost while retaining the compositing calculation.

## 3. A worked example

Use **Color transpose** as the left matrix and **Ray weights** as the right. Predict the shape of **Pixel RGB** and compute the top-left entry.

![Color transpose times Ray weights gives Pixel RGB](../diagrams/matrix/23_nerf.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/4\\1/8\end{bmatrix}=\begin{bmatrix}1/2\\1/4\\1/8\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (0)(1/4) + (0)(1/8)=1/2$. Three intervals with opacity one half give the displayed weights. The remaining 0.125 reaches the background. The product alone is the color over black.

## 4. Why is brightness bounded when all colors are in range?

Since $T_1=1$, summing the telescoping weights gives $1-T_{n+1}$. Including the background yields a convex combination of colors in range.

### Why should changing sample spacing change opacity?

A constant-density interval of length $\delta$ transmits $e^{-\sigma\delta}$. Splitting it into two equal halves gives transmission $e^{-\sigma\delta/2}e^{-\sigma\delta/2}=e^{-\sigma\delta}$. Keeping the original opacity for both halves would make the same physical material appear denser.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Samples per ray | depth resolution | thin surfaces missed | slow rendering |

**Strength.** The same scene representation produces many views.

**Assumptions and limitations.** Accurate camera calibration and sufficiently diverse views matter. Moving objects violate a static field assumption.

**Time and space.** For $R$ rays and $n$ samples of network cost $F$, work is $O(RnF)$. Storing sample colors and densities takes $O(Rn)$ memory.

## 6. Experiment

Increase the opacity of three colored layers and track contributions including the remaining background transmittance.

<details>
<summary>Interpret the diagnostic</summary>

All four weights must sum to one. The front color dominates as opacity approaches one.

</details>

## 7. Problem set

1. Why is brightness bounded when all colors are in range?
2. Use **Color transpose** as the left matrix and **Ray weights** as the right. Predict the shape of **Pixel RGB** and compute the top-left entry.
3. Increase the opacity of three colored layers and track contributions including the remaining background transmittance.

[Open the problem set](../notebooks/23_nerf.ipynb) · [3D Reconstruction and SLAM](../notes/11_reconstruction_slam.md) · [3D Gaussian Splatting](../notes/24_gaussian_splatting.md)

Further reading · [NeRF](https://arxiv.org/abs/2003.08934) · [Instant-NGP](https://arxiv.org/abs/2201.05989)
